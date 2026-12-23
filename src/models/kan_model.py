"""
KAN-based Image Classification Model for IoT Devices.
This module implements a lightweight Kolmogorov-Arnold Network architecture 
optimized for person detection on resource-constrained devices.

Author: Oleksandr Kuznetsov
Date: March 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from kan import KAN
import numpy as np

class StochasticDepth(nn.Module):
    """
    Implements Stochastic Depth regularization technique.
    During training, randomly drops entire layers with probability p.
    """
    def __init__(self, drop_prob=0.0):
        super(StochasticDepth, self).__init__()
        self.drop_prob = drop_prob
        
    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device) < keep_prob
        return x * random_tensor / keep_prob

class ImagePreprocessor(nn.Module):
    """
    Preprocessing module to convert image features to format suitable for KAN.
    Uses lightweight convolutional layers to extract features while keeping parameters low.
    """
    def __init__(self, input_channels=3, output_features=48, img_size=128, 
                 conv_channels=[16, 32, 64], kernel_size=3, pool_kernel_size=2,
                 final_pool_size=4, use_batch_norm=True, dropout_rate=0.1,
                 stochastic_depth_rate=0.0):
        super(ImagePreprocessor, self).__init__()
        
        self.conv_layers = nn.ModuleList()
        in_channels = input_channels
        num_blocks = len(conv_channels)
        self.kernel_sizes = self._resolve_kernel_sizes(kernel_size, num_blocks)
        
        # Create convolutional layers dynamically based on config
        for i, out_channels in enumerate(conv_channels):
            # Calculate current stochastic depth probability
            # Linearly increase probability from 0 -> stochastic_depth_rate
            curr_stochastic_depth_prob = stochastic_depth_rate * i / (num_blocks - 1) if num_blocks > 1 else 0
            
            block_kernel_size = self.kernel_sizes[i]
            conv_block = []
            # Convolution
            conv_block.append(nn.Conv2d(in_channels, out_channels, kernel_size=block_kernel_size, 
                                        stride=1, padding=block_kernel_size//2))
            
            # Normalization
            if use_batch_norm:
                conv_block.append(nn.BatchNorm2d(out_channels))
            
            # Activation
            conv_block.append(nn.ReLU(inplace=True))
            
            # Dropout for regularization
            if dropout_rate > 0:
                conv_block.append(nn.Dropout2d(dropout_rate))
            
            # Pooling
            conv_block.append(nn.MaxPool2d(kernel_size=pool_kernel_size, stride=2))
            
            # Stochastic depth
            if stochastic_depth_rate > 0 and i < num_blocks - 1:  # No stochastic depth for last layer
                conv_block.append(StochasticDepth(curr_stochastic_depth_prob))
            
            self.conv_layers.append(nn.Sequential(*conv_block))
            in_channels = out_channels
        
        # Final pooling
        self.final_pool = nn.AdaptiveAvgPool2d((final_pool_size, final_pool_size))
        
        # Calculate feature size after convolutions and pooling
        self.feature_size = conv_channels[-1] * final_pool_size * final_pool_size
        
        # Linear projection to desired output feature size
        self.projection = nn.Sequential(
            nn.Linear(self.feature_size, output_features),
            nn.BatchNorm1d(output_features) if use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        )
        
    @staticmethod
    def _resolve_kernel_sizes(kernel_size, num_blocks):
        """Normalize ``kernel_size`` (int or per-block list/tuple) to a list of ints."""
        if isinstance(kernel_size, (list, tuple)):
            kernel_sizes = [int(k) for k in kernel_size]
            if len(kernel_sizes) != num_blocks:
                raise ValueError(
                    f"kernel_size list has {len(kernel_sizes)} entries, "
                    f"but conv_channels defines {num_blocks} blocks"
                )
        else:
            kernel_sizes = [int(kernel_size)] * num_blocks
        for k in kernel_sizes:
            if k < 1:
                raise ValueError(f"kernel_size must be a positive integer, got {k}")
        return kernel_sizes
        
    def forward(self, x):
        # Apply each convolutional block
        for conv_block in self.conv_layers:
            x = conv_block(x)
        
        # Apply final pooling
        x = self.final_pool(x)
        
        # Flatten and project
        x = x.flatten(1)
        x = self.projection(x)
        
        return x


def _conv_bn_silu(in_channels, out_channels, stride=1):
    """Return a Conv2d(3x3, bias=False) -> BatchNorm2d -> SiLU layer sequence."""
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    ]


class DualPool(nn.Module):
    """Concatenate global average and global max pooling along channels."""

    def __init__(self):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        return torch.cat(
            [self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)],
            dim=1,
        )


def _make_projection(in_channels, output_features, dropout_rate=0.05):
    """Build Dropout -> Linear(bias=False) -> BatchNorm1d -> Tanh projection head."""
    return nn.Sequential(
        nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
        nn.Linear(in_channels * 2, output_features, bias=False),
        nn.BatchNorm1d(output_features),
        nn.Tanh(),
    )


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block using 1x1 convolutions."""

    def __init__(self, c, r=4):
        super().__init__()
        if r < 1:
            raise ValueError(f"SEBlock reduction ratio must be >= 1, got {r}")
        rc = max(1, c // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, rc, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(rc, c, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResBasicBlock(nn.Module):
    """Standard 3x3 residual basic block with BatchNorm2d and SiLU."""

    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Sequential(*_conv_bn_silu(c, c, stride=1))
        self.conv2 = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.conv2(self.conv1(x)))


class FastResSEPreprocessor(nn.Module):
    """SIMD-friendly 3x3 Residual Conv + final SE + DualPool + BN+Tanh preprocessor."""

    DEFAULT_STAGE_CHANNELS = (16, 24, 36, 56)

    def __init__(self, input_channels=3, output_features=32,
                 stage_channels=None, se_reduction=4, dropout_rate=0.05,
                 img_size=128):
        super().__init__()
        channels = (
            self.DEFAULT_STAGE_CHANNELS
            if stage_channels is None
            else tuple(int(c) for c in stage_channels)
        )
        if len(channels) != 4 or any(c <= 0 for c in channels):
            raise ValueError(
                f"FastResSEPreprocessor requires 4 positive stage_channels, got {channels}"
            )
        c0, c1, c2, c3 = channels
        self.stage_channels = channels
        self.cnn = nn.Sequential(
            *_conv_bn_silu(input_channels, c0, stride=2),
            *_conv_bn_silu(c0, c1, stride=2),
            ResBasicBlock(c1),
            *_conv_bn_silu(c1, c2, stride=2),
            ResBasicBlock(c2),
            *_conv_bn_silu(c2, c3, stride=2),
            SEBlock(c3, r=se_reduction),
        )
        self.dual_pool = DualPool()
        self.projection = _make_projection(c3, output_features, dropout_rate=dropout_rate)

    def forward(self, x):
        return self.projection(self.dual_pool(self.cnn(x)))


class MBConvSEBlock(nn.Module):
    """Inverted residual MobileNet block with Squeeze-and-Excitation."""

    def __init__(self, cin, cout, stride=1, expand=2, se_r=4):
        super().__init__()
        if expand < 1:
            raise ValueError(f"MBConvSEBlock expand ratio must be >= 1, got {expand}")
        mid = cin * expand
        self.use_res = (stride == 1 and cin == cout)
        layers = []
        if expand != 1:
            layers.extend([
                nn.Conv2d(cin, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(mid, mid, kernel_size=3, stride=stride, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            SEBlock(mid, r=se_r),
            nn.Conv2d(mid, cout, kernel_size=1, bias=False),
            nn.BatchNorm2d(cout),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


class MBConvSEPreprocessor(nn.Module):
    """5-stage 7-block MBConv-SE + DualPool + BN+Tanh preprocessor."""

    DEFAULT_STAGE_CHANNELS = (16, 24, 40, 64, 96)

    def __init__(self, input_channels=3, output_features=64,
                 stage_channels=None, expand_ratio=2, se_reduction=4,
                 dropout_rate=0.05, img_size=128):
        super().__init__()
        channels = (
            self.DEFAULT_STAGE_CHANNELS
            if stage_channels is None
            else tuple(int(c) for c in stage_channels)
        )
        if len(channels) != 5 or any(c <= 0 for c in channels):
            raise ValueError(
                f"MBConvSEPreprocessor requires 5 positive stage_channels, got {channels}"
            )
        c0, c1, c2, c3, c4 = channels
        self.stage_channels = channels
        self.stem = nn.Sequential(*_conv_bn_silu(input_channels, c0, stride=2))
        block_specs = [
            (c0, c0, 1),
            (c0, c1, 2),
            (c1, c1, 1),
            (c1, c2, 2),
            (c2, c2, 1),
            (c2, c3, 2),
            (c3, c4, 2),
        ]
        self.stages = nn.Sequential(
            *[
                MBConvSEBlock(cin, cout, stride=s, expand=expand_ratio, se_r=se_reduction)
                for cin, cout, s in block_specs
            ]
        )
        self.dual_pool = DualPool()
        self.projection = _make_projection(c4, output_features, dropout_rate=dropout_rate)

    def forward(self, x):
        return self.projection(self.dual_pool(self.stages(self.stem(x))))


class _CompatBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d that handles legacy empty (C, 0) tensors without mutating caller's dict."""

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        bn_keys = [k for k in state_dict if k.startswith(prefix)]
        if bn_keys:
            local_sd = dict(state_dict)
            own_state = self.state_dict()
            for k in bn_keys:
                local_key = k[len(prefix):]
                value = local_sd[k]
                if (local_key in own_state and isinstance(value, torch.Tensor)
                        and value.numel() == 0 and own_state[local_key].numel() > 0):
                    local_sd[k] = own_state[local_key].detach().clone()
            state_dict = local_sd
        super(_CompatBatchNorm1d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)


class RegularizedKAN(nn.Module):
    """
    A wrapper around the KAN class that adds regularization techniques
    like dropout and activation regularization.

    Two modes are supported:

    * ``enable_kan_regularization=False`` (default, legacy Baseline): the
      forward pass is exactly ``self.kan(x)``. No BatchNorm / Dropout modules
      are created inside the KAN head, so the math is identical to legacy
      Baseline checkpoints. Degenerate ``bn_layers.*`` tensors of shape
      ``(C, 0)`` found in legacy checkpoints are silently ignored on load.
    * ``enable_kan_regularization=True`` (regularized mode): the pykan
      layers are executed one by one and ``BatchNorm1d(width[i+1])`` (if
      ``use_batchnorm``) and ``Dropout(dropout_rate)`` (if ``dropout_rate > 0``)
      are applied between hidden KAN layers. Hidden activations are collected
      for the ``activation_l1`` penalty.
    """
    def __init__(self, width, grid=4, degree=3, 
                 dropout_rate=0.0, use_batchnorm=False, activation_l1=0.0, seed=42,
                 enable_kan_regularization=False):
        super(RegularizedKAN, self).__init__()
        
        # pykan's MultKAN.__init__ mutates the passed ``width`` list in-place
        # (e.g. 32 -> [32, 0]); keep a private integer copy and hand pykan a new list.
        orig_width = [int(w) for w in width]
        self.orig_width = orig_width
        
        # auto_save=False: never write checkpoints into ./model/ on construction.
        self.kan = KAN(width=list(orig_width), grid=grid, k=degree, seed=seed,
                       auto_save=False)
        self.kan.speed()
        self.dropout_rate = dropout_rate
        self.use_batchnorm = use_batchnorm
        self.activation_l1 = activation_l1
        self.enable_kan_regularization = bool(enable_kan_regularization)
        self.n_layers = len(orig_width) - 1  # Number of KAN layers
        
        # Regularization modules between KAN layers exist only in regularized mode.
        # (BatchNorm/Dropout init consumes no RNG, so legacy Baseline init is unaffected.)
        if self.enable_kan_regularization and use_batchnorm:
            self.bn_layers = nn.ModuleList([
                _CompatBatchNorm1d(orig_width[i+1]) for i in range(len(orig_width)-2)
            ])
        else:
            self.bn_layers = None
        
        if self.enable_kan_regularization and dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)
        else:
            self.dropout = None
        
        # Store activations for regularization if needed
        self.activations = []
        
    # ------------------------------------------------------------------ #
    # Checkpoint backward compatibility
    # ------------------------------------------------------------------ #
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Drop legacy degenerate ``bn_layers.*`` keys in Baseline mode without mutating caller's dict.

        Legacy Baseline code created ``nn.BatchNorm1d([C, 0])`` (because pykan had
        mutated ``width``), producing ``(C, 0)``-shaped, never-used tensors.
        * Baseline mode (no ``bn_layers``): every ``bn_layers.*`` key is dropped
          from a local copy before delegating to ``super()._load_from_state_dict``.
        * Regularized mode: ``_CompatBatchNorm1d`` replaces empty ``(C, 0)`` tensors
          with freshly initialized buffers on a local copy, without mutating ``state_dict``.
        """
        bn_prefix = prefix + 'bn_layers.'
        if self.bn_layers is None and any(k.startswith(bn_prefix) for k in state_dict):
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith(bn_prefix)}
        super(RegularizedKAN, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)
    
    # ------------------------------------------------------------------ #
    # Device handling
    # ------------------------------------------------------------------ #
    def _sync_kan_device(self):
        """Propagate the real parameter device to pykan's non-tensor state.

        ``nn.Module.to()`` on a parent module bypasses ``MultKAN.to()``, leaving
        ``kan.device`` and the unregistered index tensor ``kan.input_id`` on the
        old device. Called after every ``_apply`` (``to``/``cuda``/``cpu``/...).
        """
        try:
            device = next(self.kan.parameters()).device
        except StopIteration:
            return
        self.kan.device = device
        if isinstance(getattr(self.kan, 'input_id', None), torch.Tensor):
            self.kan.input_id = self.kan.input_id.to(device)
        for layer in list(self.kan.act_fun) + list(self.kan.symbolic_fun):
            layer.device = device
    
    def _apply(self, fn, *args, **kwargs):
        result = super(RegularizedKAN, self)._apply(fn, *args, **kwargs)
        self._sync_kan_device()
        return result
    
    def to(self, *args, **kwargs):
        """Move/cast the module and keep pykan's ``device``/``input_id`` in sync."""
        module = super(RegularizedKAN, self).to(*args, **kwargs)
        self._sync_kan_device()
        return module
    
    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def _forward_regularized(self, x, collect_activations):
        """Layer-by-layer pykan forward with BatchNorm/Dropout between hidden layers.

        Mirrors ``MultKAN.forward`` (without multiplication nodes and without
        saving visualization activations).
        """
        kan = self.kan
        x = x[:, kan.input_id.long()]
        for l in range(kan.depth):
            x_numerical, _, _, _ = kan.act_fun[l](x)
            if kan.symbolic_enabled:
                x_symbolic, _ = kan.symbolic_fun[l](x)
            else:
                x_symbolic = 0.
            x = x_numerical + x_symbolic
            # subnode affine transform
            x = kan.subnode_scale[l][None, :] * x + kan.subnode_bias[l][None, :]
            if kan.width[l + 1][1] > 0:
                raise NotImplementedError(
                    "Multiplication nodes are not supported in regularized mode")
            # node affine transform
            x = kan.node_scale[l][None, :] * x + kan.node_bias[l][None, :]
            
            if l < kan.depth - 1:
                if self.bn_layers is not None:
                    x = self.bn_layers[l](x)
                if self.dropout is not None:
                    x = self.dropout(x)
                if collect_activations:
                    self.activations.append(x)
        return x
        
    def forward(self, x):
        # Reset activations
        self.activations = []
        collect = self.activation_l1 > 0 and self.training
        
        if self.enable_kan_regularization:
            x = self._forward_regularized(x, collect_activations=collect)
            if collect:
                # Output is appended last and excluded from the penalty.
                self.activations.append(x)
            return x
        
        # Legacy Baseline path: identical to the original forward pass
        # Store the input for activation regularization if needed
        if collect:
            self.activations.append(x)
        
        # Process through KAN
        x = self.kan(x)
        
        # Add output to activations
        if collect:
            self.activations.append(x)
        
        return x
    
    def get_activation_regularization(self):
        """Calculate L1 regularization on activations (sparsity)"""
        if self.activation_l1 <= 0 or not self.activations:
            return 0.0
        
        # Apply L1 regularization to all activations except output
        reg_loss = 0.0
        for act in self.activations[:-1]:  # Exclude output layer
            reg_loss += torch.mean(torch.abs(act)) * self.activation_l1
        
        return reg_loss
    
    def plot_groups(self, save_dir='figures'):
        """Visualize KAN splines and save to directory"""
        try:
            self.kan.plot_groups(save_dir=save_dir)
        except AttributeError:
            print("KAN implementation doesn't support plot_groups. Using available visualization...")
            try:
                self.kan.plot(save_dir=save_dir)
            except AttributeError:
                print("KAN visualization methods not available in this implementation.")


class KANImageClassifier(nn.Module):
    """
    KAN-based image classifier optimized for resource-constrained IoT devices.
    Combines convolutional feature extraction with KAN for efficient processing.
    Includes regularization techniques to prevent overfitting.
    """
    def __init__(self, input_channels=3, img_size=128, num_classes=2, feature_dim=48, 
                 kan_hidden_dims=[24, 12], kan_grid=4, kan_degree=3, conv_channels=[16, 32, 64],
                 use_batch_norm=True, dropout_rate=0.1, activation_l1=0.0, 
                 stochastic_depth_rate=0.0, seed=42, kernel_size=3,
                 enable_kan_regularization=False,
                 preprocessor_type='legacy_cnn', stage_channels=None,
                 se_reduction=4, mbconv_expand_ratio=2):
        super(KANImageClassifier, self).__init__()
        
        self.input_channels = input_channels
        self.img_size = img_size
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.preprocessor_type = preprocessor_type
        
        # Image preprocessing network
        if preprocessor_type == 'legacy_cnn':
            self.preprocessor = ImagePreprocessor(
                input_channels=input_channels,
                output_features=feature_dim,
                img_size=img_size,
                conv_channels=conv_channels,
                kernel_size=kernel_size,
                use_batch_norm=use_batch_norm,
                dropout_rate=dropout_rate,
                stochastic_depth_rate=stochastic_depth_rate
            )
        elif preprocessor_type == 'fastres_se':
            self.preprocessor = FastResSEPreprocessor(
                input_channels=input_channels,
                output_features=feature_dim,
                stage_channels=stage_channels,
                se_reduction=se_reduction,
                dropout_rate=dropout_rate,
                img_size=img_size,
            )
        elif preprocessor_type == 'mbconv_se':
            self.preprocessor = MBConvSEPreprocessor(
                input_channels=input_channels,
                output_features=feature_dim,
                stage_channels=stage_channels,
                expand_ratio=mbconv_expand_ratio,
                se_reduction=se_reduction,
                dropout_rate=dropout_rate,
                img_size=img_size,
            )
        else:
            raise ValueError(
                f"Unknown preprocessor_type '{preprocessor_type}'. "
                "Expected one of ('legacy_cnn', 'fastres_se', 'mbconv_se')."
            )
        
        # KAN network for classification with regularization
        kan_width = [int(feature_dim)] + [int(d) for d in kan_hidden_dims] + [int(num_classes)]
        self.kan = RegularizedKAN(
            width=kan_width,
            grid=kan_grid,
            degree=kan_degree,
            dropout_rate=dropout_rate,
            use_batchnorm=use_batch_norm,
            activation_l1=activation_l1,
            seed=seed,
            enable_kan_regularization=enable_kan_regularization
        )
        
    def forward(self, x):
        # Preprocess image to extract features
        features = self.preprocessor(x)
        
        # Process features through KAN
        output = self.kan(features)
        
        return output
    
    def get_model_size(self):
        """Calculate model size in MB"""
        # Total model size
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        
        # CNN preprocessor size
        cnn_size = 0
        for param in self.preprocessor.parameters():
            cnn_size += param.nelement() * param.element_size()
        
        # KAN size
        kan_size = 0
        for param in self.kan.parameters():
            kan_size += param.nelement() * param.element_size()
        
        total_mb = param_size / (1024 * 1024)
        cnn_mb = cnn_size / (1024 * 1024)
        kan_mb = kan_size / (1024 * 1024)
        
        return total_mb
    
    def get_parameter_count(self):
        """Return total and trainable parameter counts"""
        # Total parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # CNN preprocessor parameters
        cnn_params = sum(p.numel() for p in self.preprocessor.parameters())
        cnn_trainable = sum(p.numel() for p in self.preprocessor.parameters() if p.requires_grad)
        
        # KAN parameters
        kan_params = sum(p.numel() for p in self.kan.parameters())
        kan_trainable = sum(p.numel() for p in self.kan.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'non_trainable': total_params - trainable_params,
            'cnn': cnn_params,
            'kan': kan_params
        }
    
    def get_activation_regularization(self):
        """Get activation regularization from KAN"""
        return self.kan.get_activation_regularization()
    
    def visualize_splines(self, save_dir='figures'):
        """Visualize KAN splines and save to directory"""
        self.kan.plot_groups(save_dir=save_dir)