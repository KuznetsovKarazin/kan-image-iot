"""
Training Pipeline for KAN-based Person Detection Model.
This module implements the complete training workflow for a KAN model
optimized for efficient person detection on resource-constrained devices.
Includes advanced regularization techniques to prevent overfitting.

Author: Oleksandr Kuznetsov
Date: March 2025
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import (
    ReduceLROnPlateau, CosineAnnealingLR, StepLR, OneCycleLR,
    LinearLR, SequentialLR
)
import numpy as np
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
import argparse
import json
import random
from sklearn.model_selection import KFold

# Add the parent directory to Python's path to find the config module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set up multi-threading optimizations
torch.set_num_threads(os.cpu_count() or 1)

# Import project modules
from models.kan_model import KANImageClassifier
from utils.metrics import AverageMeter, accuracy
from utils.visualization import plot_training_curves, plot_confusion_matrix, show_misclassified
from utils.device import resolve_device

# Import configuration from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_CONFIG, AUGMENTATION_CONFIG, PREPROCESSOR_CONFIG, 
    KAN_CONFIG, TRAINING_CONFIG, get_experiment_paths
)

CONFIG_SECTIONS = {
    'DATASET_CONFIG': DATASET_CONFIG,
    'AUGMENTATION_CONFIG': AUGMENTATION_CONFIG,
    'PREPROCESSOR_CONFIG': PREPROCESSOR_CONFIG,
    'KAN_CONFIG': KAN_CONFIG,
    'TRAINING_CONFIG': TRAINING_CONFIG,
}

def seed_everything(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def initialize_amp(precision, device_type='cpu'):
    """Initialize Automatic Mixed Precision (AMP) based on precision and device type"""
    use_amp = precision in ['mixed', 'float16']
    scaler = None
    
    if use_amp:
        if device_type == 'cuda' and torch.cuda.is_available():
            if hasattr(torch.amp, 'GradScaler'):
                scaler = torch.amp.GradScaler('cuda')
            else:
                scaler = torch.cuda.amp.GradScaler()
            print("Using Automatic Mixed Precision (AMP) training")
            if precision == 'float16':
                # Use full FP16 training (more aggressive, higher performance, less stable)
                print("Warning: Using full FP16 precision may be unstable. Consider 'mixed' for better stability.")
            
            # Preserve deterministic mode if seed_everything enabled it
            if hasattr(torch.backends.cudnn, 'benchmark') and not torch.backends.cudnn.deterministic:
                torch.backends.cudnn.benchmark = True
                print("CUDNN benchmark enabled for better performance")
            
            if hasattr(torch.backends.cudnn, 'allow_tf32') and torch.cuda.get_device_capability()[0] >= 8:
                # Enable TF32 format on Ampere (SM80) or later GPUs (A100, A6000, A10, RTX 30 series, etc.)
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = True
                print("TF32 enabled for Tensor Cores on supported GPUs")
        else:
            # AMP not available on CPU, disable it
            use_amp = False
            print("Warning: AMP requested but not available on CPU. Using float32 precision.")
    
    return use_amp, scaler

class MixUpCutMixTransform:
    """
    Implements MixUp and CutMix data augmentation techniques.
    These are effective regularization methods that improve model generalization.
    
    MixUp: Blends two images and their labels with a weight sampled from a beta distribution.
    CutMix: Replaces a random region of one image with a patch from another, adjusting labels accordingly.
    """
    def __init__(self, mixup_alpha=0.2, cutmix_alpha=0.2, mixup_prob=0.5, cutmix_prob=0.5):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.mixup_prob = mixup_prob
        self.cutmix_prob = cutmix_prob
        self.mode = None
        
    def mixup(self, inputs, targets):
        """MixUp augmentation"""
        batch_size = inputs.size(0)
        indices = torch.randperm(batch_size).to(inputs.device)
        
        # Sample lambda from beta distribution
        if self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else:
            lam = 1.0
            
        # Create mixed inputs and targets
        mixed_inputs = lam * inputs + (1 - lam) * inputs[indices]
        
        return mixed_inputs, targets, targets[indices], lam
    
    def cutmix(self, inputs, targets):
        """CutMix augmentation"""
        batch_size = inputs.size(0)
        indices = torch.randperm(batch_size).to(inputs.device)
        
        # Sample lambda from beta distribution
        if self.cutmix_alpha > 0:
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
        else:
            lam = 1.0
            
        # Get dimensions
        h, w = inputs.size()[2:]
        
        # Random cut region
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_ratio)
        cut_h = int(h * cut_ratio)
        
        # Random center point
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        
        # Boundary
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)
        
        # Apply cutmix
        inputs_copy = inputs.clone()
        inputs_copy[:, :, bby1:bby2, bbx1:bbx2] = inputs[indices, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda proportionally to area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
        
        return inputs_copy, targets, targets[indices], lam
    
    def __call__(self, inputs, targets):
        """Apply either MixUp, CutMix, or no augmentation based on probability"""
        r = np.random.rand()
        
        if r < self.mixup_prob and self.mixup_alpha > 0:
            self.mode = 'mixup'
            return self.mixup(inputs, targets)
        elif r < self.mixup_prob + self.cutmix_prob and self.cutmix_alpha > 0:
            self.mode = 'cutmix'
            return self.cutmix(inputs, targets)
        else:
            self.mode = 'none'
            return inputs, targets, targets, 1.0

class EMA:
    """
    Exponential Moving Average for model weights.
    Maintains a shadow copy of model weights updated as an exponential moving average
    of the trained weights. This often leads to better generalization.
    """
    def __init__(self, model, decay=0.999, device=None):
        self.model = model
        self.decay = decay
        self.device = device
        self.shadow = {}
        self.backup = {}
        self.buffer_backup = {}
        self.register()
    
    def register(self):
        """Register model parameters for EMA tracking"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()
    
    def update(self):
        """Update EMA parameters"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
                self.shadow[name] = new_average.clone().detach()
    
    def apply_shadow(self):
        """Apply EMA parameters to model (backing up parameters and buffers)"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data.clone().detach()
                param.data = self.shadow[name]
        self.buffer_backup = {
            name: buf.data.clone().detach()
            for name, buf in self.model.named_buffers()
        }
    
    def restore(self):
        """Restore original parameters and buffers to model"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}
        for name, buf in self.model.named_buffers():
            if name in self.buffer_backup:
                buf.data.copy_(self.buffer_backup[name])
        self.buffer_backup = {}


@torch.no_grad()
def sync_ema_bn(model, dataloader, device):
    """Recompute BatchNorm running statistics for the active (EMA) model weights."""
    if dataloader is None:
        return
    momenta = {}
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            momenta[module] = module.momentum
            module.momentum = None
    if not momenta:
        return

    was_training = model.training
    model.train()
    non_blocking = torch.device(device).type == 'cuda'
    try:
        for batch in dataloader:
            inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
            if inputs.size(0) < 2:
                continue
            inputs = inputs.to(device, non_blocking=non_blocking)
            model(inputs)
    finally:
        for bn_module, orig_momentum in momenta.items():
            bn_module.momentum = orig_momentum
        model.train(was_training)

def get_transforms(config, is_training=True):
    """
    Create data transformations based on configuration
    
    Args:
        config: Augmentation configuration
        is_training: Whether this is for training set
        
    Returns:
        torchvision transforms composition
    """
    img_size = DATASET_CONFIG['img_size']
    
    if is_training:
        transform_list = [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=config['horizontal_flip_prob']),
        ]
        
        # Add training-specific transforms
        if config['enable_random_affine']:
            transform_list.append(
                transforms.RandomAffine(
                    degrees=config['rotation_degrees'],
                    translate=config['translate'],
                    scale=config['scale']
                )
            )
        else:
            # Add individual transforms
            transform_list.append(transforms.RandomRotation(degrees=config['rotation_degrees']))
            
        if config['enable_random_perspective']:
            transform_list.append(transforms.RandomPerspective(distortion_scale=0.2, p=0.5))
            
        if config['enable_color_jitter']:
            transform_list.append(transforms.ColorJitter(
                brightness=config['brightness'],
                contrast=config['contrast'],
                saturation=config['saturation'],
                hue=config['hue']
            ))
            
        if config['enable_random_grayscale']:
            transform_list.append(transforms.RandomGrayscale(p=config.get('random_grayscale_prob', 0.10)))
            
        if config['random_erase_prob'] > 0:
            transform_list.append(transforms.ToTensor())
            transform_list.append(transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            ))
            transform_list.append(transforms.RandomErasing(
                p=config['random_erase_prob'],
                scale=config['random_erase_scale']
            ))
        else:
            transform_list.append(transforms.ToTensor())
            transform_list.append(transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            ))
    else:
        # Validation/test transforms - just resize, convert to tensor, and normalize
        transform_list = [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
    
    return transforms.Compose(transform_list)

def compute_class_weights(dataset):
    """Calculate class weights for handling class imbalance"""
    if hasattr(dataset, 'targets'):
        labels = dataset.targets
        class_counts = np.bincount(labels)
    else:
        # For ImageFolder, extract targets
        labels = [y for _, y in dataset.samples]
        class_counts = np.bincount(labels)
    
    total = len(labels)
    weights = [total / (count * len(class_counts)) for count in class_counts]
    return torch.FloatTensor(weights)

def train_one_epoch(model, dataloader, criterion, optimizer, device, 
                    mixup_cutmix=None, gradient_clip_val=0.0, ema=None):
    """Train model for one epoch with various regularization techniques"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Use non-blocking transfers with GPU
    non_blocking = device.type == 'cuda'
    
    for inputs, targets in tqdm(dataloader, desc="Training"):
        inputs, targets = inputs.to(device, non_blocking=non_blocking), targets.to(device, non_blocking=non_blocking)
        
        # Apply mixup or cutmix if provided
        if mixup_cutmix is not None:
            inputs, targets_a, targets_b, lam = mixup_cutmix(inputs, targets)
            
            # Forward pass
            outputs = model(inputs)
            
            # Compute loss with mixed targets
            loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
            
            # For accuracy calculation (using dominant label)
            _, predicted = outputs.max(1)
            if lam > 0.5:
                correct += predicted.eq(targets_a).sum().item()
            else:
                correct += predicted.eq(targets_b).sum().item()
        else:
            # Standard forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Calculate accuracy
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
        
        # Add activation regularization if available
        if hasattr(model, 'get_activation_regularization'):
            activation_reg = model.get_activation_regularization()
            loss = loss + activation_reg
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping if enabled
        if gradient_clip_val > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_val)
            
        optimizer.step()
        
        # Update EMA if provided
        if ema is not None:
            ema.update()
        
        # Update statistics
        running_loss += loss.item() * inputs.size(0)
        total += targets.size(0)
            
    return running_loss / total, 100. * correct / total

def validate(model, dataloader, criterion, device):
    """Validate model on validation set"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Use non-blocking transfers with GPU
    non_blocking = device.type == 'cuda'
    
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Validating"):
            inputs, targets = inputs.to(device, non_blocking=non_blocking), targets.to(device, non_blocking=non_blocking)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
    return running_loss / total, 100. * correct / total

def get_optimizer(optimizer_name, model_parameters, lr, weight_decay):
    """Create optimizer based on configuration"""
    if optimizer_name.lower() == 'adam':
        return optim.Adam(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'adamw':
        return optim.AdamW(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'sgd':
        return optim.SGD(model_parameters, lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        print(f"Warning: Unknown optimizer {optimizer_name}, using AdamW")
        return optim.AdamW(model_parameters, lr=lr, weight_decay=weight_decay)

def get_scheduler(scheduler_name, optimizer, epochs, steps_per_epoch=None, **kwargs):
    """Create learning rate scheduler based on configuration"""
    if scheduler_name.lower() == 'reducelr':
        return ReduceLROnPlateau(
            optimizer, 
            mode='min', 
            factor=kwargs.get('factor', 0.5),
            patience=kwargs.get('patience', 3),
            min_lr=1e-6
        )
    elif scheduler_name.lower() == 'cosine':
        return CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=kwargs.get('min_lr', 1e-6)
        )
    elif scheduler_name.lower() == 'warmup_cosine':
        warmup_epochs = int(kwargs.get('warmup_epochs', TRAINING_CONFIG.get('warmup_epochs', 0)))
        min_lr = kwargs.get('min_lr', 1e-6)
        if warmup_epochs <= 0:
            return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)
        return SequentialLR(
            optimizer,
            [
                LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs),
                CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=min_lr),
            ],
            milestones=[warmup_epochs],
        )
    elif scheduler_name.lower() == 'step':
        return StepLR(
            optimizer,
            step_size=kwargs.get('step_size', 10),
            gamma=kwargs.get('gamma', 0.5)
        )
    elif scheduler_name.lower() == 'onecycle' and steps_per_epoch is not None:
        return OneCycleLR(
            optimizer,
            max_lr=optimizer.param_groups[0]['lr'],
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=kwargs.get('pct_start', 0.3),
            div_factor=kwargs.get('div_factor', 25.0),
            final_div_factor=kwargs.get('final_div_factor', 10000.0)
        )
    else:
        print(f"Warning: Unknown scheduler {scheduler_name}, using CosineAnnealingLR")
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

def _to_jsonable(value):
    """Recursively convert Path objects (and tuples) into JSON-friendly values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value

def save_config(config_dict, save_path):
    """Save configuration to JSON file (without mutating the global config dicts)"""
    with open(save_path, 'w') as f:
        json.dump(_to_jsonable(config_dict), f, indent=2)

def _build_checkpoint_model_info(model, val_acc, val_loss, train_acc, train_loss):
    """Build checkpoint metadata dict from active config and model stats."""
    param_counts = model.get_parameter_count()
    model_size_mb = model.get_model_size()
    return {
        'config': {
            'img_size': DATASET_CONFIG['img_size'],
            'preprocessor': {
                'preprocessor_type': PREPROCESSOR_CONFIG.get('preprocessor_type', 'legacy_cnn'),
                'input_channels': PREPROCESSOR_CONFIG['input_channels'],
                'output_features': PREPROCESSOR_CONFIG['output_features'],
                'conv_channels': PREPROCESSOR_CONFIG['conv_channels'],
                'stage_channels': PREPROCESSOR_CONFIG.get('stage_channels', None),
                'se_reduction': PREPROCESSOR_CONFIG.get('se_reduction', 4),
                'mbconv_expand_ratio': PREPROCESSOR_CONFIG.get('mbconv_expand_ratio', 2),
                'kernel_size': PREPROCESSOR_CONFIG['kernel_size'],
                'pool_kernel_size': PREPROCESSOR_CONFIG['pool_kernel_size'],
                'final_pool_size': PREPROCESSOR_CONFIG['final_pool_size'],
                'use_batch_norm': PREPROCESSOR_CONFIG['use_batch_norm'],
                'dropout_rate': PREPROCESSOR_CONFIG.get('dropout_rate', 0.0),
                'l2_regularization': PREPROCESSOR_CONFIG.get('l2_regularization', 0.0),
                'stochastic_depth_rate': PREPROCESSOR_CONFIG.get('stochastic_depth_rate', 0.0),
            },
            'kan': {
                'feature_dim': KAN_CONFIG['feature_dim'],
                'hidden_dims': KAN_CONFIG['hidden_dims'],
                'grid': KAN_CONFIG['grid'],
                'degree': KAN_CONFIG['degree'],
                'dropout_rate': KAN_CONFIG.get('dropout_rate', 0.0),
                'weight_decay': KAN_CONFIG.get('weight_decay', 0.0),
                'activation_l1': KAN_CONFIG.get('activation_l1', 0.0),
                'use_batchnorm': KAN_CONFIG.get('use_batchnorm', False),
                'enable_kan_regularization': KAN_CONFIG.get('enable_kan_regularization', False),
                'seed': KAN_CONFIG.get('seed', 42),
            },
            'augmentation': {
                'horizontal_flip_prob': AUGMENTATION_CONFIG.get('horizontal_flip_prob', 0.0),
                'rotation_degrees': AUGMENTATION_CONFIG.get('rotation_degrees', 0),
                'translate': AUGMENTATION_CONFIG.get('translate', (0.0, 0.0)),
                'scale': AUGMENTATION_CONFIG.get('scale', (1.0, 1.0)),
                'brightness': AUGMENTATION_CONFIG.get('brightness', 0.0),
                'contrast': AUGMENTATION_CONFIG.get('contrast', 0.0),
                'saturation': AUGMENTATION_CONFIG.get('saturation', 0.0),
                'hue': AUGMENTATION_CONFIG.get('hue', 0.0),
                'enable_color_jitter': AUGMENTATION_CONFIG.get('enable_color_jitter', False),
                'enable_random_affine': AUGMENTATION_CONFIG.get('enable_random_affine', False),
                'enable_random_perspective': AUGMENTATION_CONFIG.get('enable_random_perspective', False),
                'enable_random_grayscale': AUGMENTATION_CONFIG.get('enable_random_grayscale', False),
                'random_grayscale_prob': AUGMENTATION_CONFIG.get('random_grayscale_prob', 0.10),
                'random_erase_prob': AUGMENTATION_CONFIG.get('random_erase_prob', 0.0),
                'random_erase_scale': AUGMENTATION_CONFIG.get('random_erase_scale', (0.02, 0.33)),
                'mixup_alpha': AUGMENTATION_CONFIG.get('mixup_alpha', 0.0),
                'mixup_prob': AUGMENTATION_CONFIG.get('mixup_prob', 0.0),
                'cutmix_alpha': AUGMENTATION_CONFIG.get('cutmix_alpha', 0.0),
                'cutmix_prob': AUGMENTATION_CONFIG.get('cutmix_prob', 0.0),
            },
            'training': {
                'batch_size': TRAINING_CONFIG['batch_size'],
                'learning_rate': TRAINING_CONFIG['learning_rate'],
                'weight_decay': TRAINING_CONFIG['weight_decay'],
                'lr_scheduler': TRAINING_CONFIG['lr_scheduler'],
                'warmup_epochs': TRAINING_CONFIG.get('warmup_epochs', 0),
                'optimizer': TRAINING_CONFIG['optimizer'],
                'label_smoothing': TRAINING_CONFIG.get('label_smoothing', 0.0),
                'gradient_clip_val': TRAINING_CONFIG.get('gradient_clip_val', 0.0),
                'ema_decay': TRAINING_CONFIG.get('ema_decay', 0.0),
                'enable_mixup': TRAINING_CONFIG.get('enable_mixup', False),
                'enable_cutmix': TRAINING_CONFIG.get('enable_cutmix', False),
            },
        },
        'performance': {
            'val_acc': val_acc,
            'val_loss': val_loss,
            'train_acc': train_acc,
            'train_loss': train_loss,
        },
        'model_architecture': {
            'total_params': param_counts['total'],
            'trainable_params': param_counts['trainable'],
            'cnn_params': param_counts['cnn'],
            'kan_params': param_counts['kan'],
            'model_size_mb': model_size_mb,
        },
    }

def train_single_run(model, train_loader, val_loader, criterion, optimizer, scheduler, device,
                    model_dir, figure_dir, epochs, patience, mixup_cutmix=None,
                    gradient_clip_val=0, ema=None, use_amp=False, scaler=None, fold=None):
    """Run a single training process with given configuration"""
    # Create directories if they don't exist
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(figure_dir, exist_ok=True)
    
    # Training setup
    best_val_acc = 0.0
    no_improve_epochs = 0
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'epochs': [], 'lr': []
    }
    
    fold_str = f" (Fold {fold})" if fold is not None else ""
    print(f'\nStarting training{fold_str} for {epochs} epochs...')
    start_time = time.time()
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        epoch_start = time.time()
        
        # Training
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in tqdm(train_loader, desc="Training"):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Apply mixup or cutmix if provided
            targets_a = targets_b = targets
            lam = 1.0
            if mixup_cutmix is not None:
                inputs, targets_a, targets_b, lam = mixup_cutmix(inputs, targets)
            
            # Use AMP if enabled
            if use_amp and torch.cuda.is_available():
                amp_ctx = (
                    torch.amp.autocast('cuda')
                    if hasattr(torch.amp, 'autocast')
                    else torch.cuda.amp.autocast()
                )
                with amp_ctx:
                    # Forward pass
                    outputs = model(inputs)
                    
                    # Compute loss with mixed targets if mixup/cutmix was applied
                    if mixup_cutmix is not None and mixup_cutmix.mode != 'none':
                        loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
                    else:
                        loss = criterion(outputs, targets)
                    
                    # Add activation regularization if available
                    if hasattr(model, 'get_activation_regularization'):
                        activation_reg = model.get_activation_regularization()
                        loss = loss + activation_reg
                
                # Backward and optimize with scaler
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                
                # Gradient clipping if enabled
                if gradient_clip_val > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_val)
                
                scaler.step(optimizer)
                scaler.update()
            else:
                # Standard forward pass without AMP
                outputs = model(inputs)
                
                # Compute loss with mixed targets if mixup/cutmix was applied
                if mixup_cutmix is not None and mixup_cutmix.mode != 'none':
                    loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
                else:
                    loss = criterion(outputs, targets)
                
                # Add activation regularization if available
                if hasattr(model, 'get_activation_regularization'):
                    activation_reg = model.get_activation_regularization()
                    loss = loss + activation_reg
                
                # Backward and optimize
                optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping if enabled
                if gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_val)
                
                optimizer.step()
            
            # Update EMA if provided
            if ema is not None:
                ema.update()
            
            # Update statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            
            # For accuracy calculation
            total += targets.size(0)
            if mixup_cutmix is not None and mixup_cutmix.mode != 'none':
                # Use dominant label for accuracy calculation
                if lam > 0.5:
                    correct += predicted.eq(targets_a).sum().item()
                else:
                    correct += predicted.eq(targets_b).sum().item()
            else:
                correct += predicted.eq(targets).sum().item()
        
        train_loss = running_loss / total
        train_acc = 100. * correct / total
        
        # Validation (with EMA weights + synchronized BN buffers if enabled)
        if ema is not None:
            ema.apply_shadow()
            sync_ema_bn(model, train_loader, device)
        
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()
        
        # Save statistics
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['epochs'].append(epoch + 1)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        epoch_time = time.time() - epoch_start
        print(f"Training   - Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%")
        print(f"Validation - Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}%")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"Epoch time: {epoch_time:.2f} seconds")
        
        # Save best model (model currently holds EMA weights + synced BN buffers if enabled)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve_epochs = 0
            
            best_model_path = Path(model_dir) / 'kan_person_detector_best.pt'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history,
                'used_ema': ema is not None,
                'model_info': _build_checkpoint_model_info(
                    model, val_acc, val_loss, train_acc, train_loss
                ),
            }, best_model_path)
            
            print(f"New best model saved! Accuracy: {val_acc:.2f}%")
        else:
            no_improve_epochs += 1
            print(f"No improvement for {no_improve_epochs} epochs")
        
        # Save checkpoint every N epochs (while EMA weights + synced BN buffers are active)
        if TRAINING_CONFIG['save_checkpoints'] and (epoch + 1) % TRAINING_CONFIG['checkpoint_interval'] == 0:
            checkpoint_path = Path(model_dir) / f'kan_person_detector_epoch_{epoch+1}.pt'
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history,
                'used_ema': ema is not None,
                'model_info': _build_checkpoint_model_info(
                    model, val_acc, val_loss, train_acc, train_loss
                ),
            }, checkpoint_path)
            
            print(f"Checkpoint saved: {checkpoint_path}")
        
        # Restore live training weights and buffers after validation/checkpointing
        if ema is not None:
            ema.restore()
        
        # Early stopping
        if no_improve_epochs >= patience:
            print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break
    
    # Total training time
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    # Plot training curves
    plot_training_curves(history, save_dir=figure_dir)
    
    # Save final model with EMA weights + synchronized BN buffers if available
    if ema is not None:
        ema.apply_shadow()
        sync_ema_bn(model, train_loader, device)
    
    final_model_path = Path(model_dir) / 'kan_person_detector_final.pt'
    torch.save({
        'epoch': len(history['epochs']),
        'model_state_dict': model.state_dict(),
        'history': history,
        'accuracy': best_val_acc,
        'used_ema': ema is not None,
        'model_info': _build_checkpoint_model_info(
            model, best_val_acc, val_loss, train_acc, train_loss
        ),
    }, final_model_path)
    
    if ema is not None:
        ema.restore()
    
    # Save training summary
    summary = {
        'training_time': training_time,
        'best_accuracy': best_val_acc,
        'final_learning_rate': optimizer.param_groups[0]['lr'],
        'total_epochs': len(history['epochs']),
        'early_stopped': len(history['epochs']) < epochs,
        'used_mixup': mixup_cutmix is not None,
        'used_ema': ema is not None,
        'used_amp': use_amp
    }
    
    summary_path = Path(model_dir).parent / 'analysis' / f'training_summary{"_fold_"+str(fold) if fold else ""}.json'
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Final model saved to: {final_model_path}")
    return best_val_acc


def build_arg_parser():
    parser = argparse.ArgumentParser(description='Train KAN Image Classifier')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to custom configuration JSON file')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--cross_val', action='store_true',
                        help='Enable cross-validation')
    parser.add_argument('--disable_mixup', action='store_true',
                        help='Disable mixup and cutmix augmentation')
    parser.add_argument('--disable_ema', action='store_true',
                        help='Disable exponential moving average')
    parser.add_argument('--precision', type=str, choices=['float32', 'mixed', 'float16'], 
                        default=None, help='Training precision')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs to train (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size (overrides config)')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Checkpoint (.pt) to initialize model weights (and optimizer state, '
                             'if present) from before training')
    # Add GPU-specific arguments
    parser.add_argument('--device', type=str, default='auto',
                        help="Device to use: 'auto' (default: cuda if available), 'cpu', 'cuda' or 'cuda:N'")
    parser.add_argument('--gpu_index', type=int, default=0,
                        help='GPU index to use if multiple GPUs available')
    return parser

def load_custom_config(config_path):
    """Load custom JSON config and update only allowlisted configuration sections."""
    with open(config_path, 'r') as f:
        custom_config = json.load(f)
    if not isinstance(custom_config, dict):
        raise ValueError(f"Custom config must be a JSON object, got {type(custom_config).__name__}")
    for key, value in custom_config.items():
        section_name = key.upper()
        if section_name in CONFIG_SECTIONS:
            if not isinstance(value, dict):
                raise ValueError(f"Config section '{key}' must be a JSON object")
            CONFIG_SECTIONS[section_name].update(value)
        elif key != 'cli_args':
            print(f"Warning: Ignoring unknown config section '{key}'")

def apply_cli_overrides(args):
    """Apply CLI hyper-parameter overrides to TRAINING_CONFIG (in-place).

    Must run BEFORE get_experiment_paths()/save_config() so that the experiment
    directory name and the saved config.json reflect the effective values.
    """
    if args.epochs is not None:
        TRAINING_CONFIG['epochs'] = int(args.epochs)
    if args.lr is not None:
        TRAINING_CONFIG['learning_rate'] = float(args.lr)
    if args.batch_size is not None:
        TRAINING_CONFIG['batch_size'] = int(args.batch_size)
    if args.precision is not None:
        TRAINING_CONFIG['precision'] = args.precision
    return TRAINING_CONFIG

def setup_experiment(args):
    """Load custom config, apply CLI overrides, seed, create experiment dirs and save config.json.

    Returns:
        (paths, seed)
    """
    if args.config:
        load_custom_config(args.config)
    
    # CLI overrides take precedence over config files
    apply_cli_overrides(args)
    
    # Set random seed
    seed = args.seed if args.seed is not None else DATASET_CONFIG['random_seed']
    seed_everything(seed)
    
    # Get paths for current experiment (name depends on batch_size / learning_rate)
    paths = get_experiment_paths()
    
    # Save configuration
    config_dict = {
        'dataset_config': DATASET_CONFIG,
        'augmentation_config': AUGMENTATION_CONFIG,
        'preprocessor_config': PREPROCESSOR_CONFIG,
        'kan_config': KAN_CONFIG,
        'training_config': TRAINING_CONFIG,
        'cli_args': vars(args),
    }
    save_config(config_dict, paths['experiment_dir'] / 'config.json')
    return paths, seed

def build_model():
    """Create KANImageClassifier from the current configuration dicts."""
    if PREPROCESSOR_CONFIG['output_features'] != KAN_CONFIG['feature_dim']:
        raise ValueError(
            f"PREPROCESSOR_CONFIG['output_features'] ({PREPROCESSOR_CONFIG['output_features']}) "
            f"must equal KAN_CONFIG['feature_dim'] ({KAN_CONFIG['feature_dim']})"
        )
    return KANImageClassifier(
        input_channels=PREPROCESSOR_CONFIG['input_channels'],
        conv_channels=PREPROCESSOR_CONFIG['conv_channels'],
        kernel_size=PREPROCESSOR_CONFIG.get('kernel_size', 3),
        img_size=DATASET_CONFIG['img_size'],
        num_classes=2,
        feature_dim=KAN_CONFIG['feature_dim'],
        kan_hidden_dims=KAN_CONFIG['hidden_dims'],
        kan_grid=KAN_CONFIG['grid'],
        kan_degree=KAN_CONFIG['degree'],
        use_batch_norm=PREPROCESSOR_CONFIG['use_batch_norm'],
        dropout_rate=KAN_CONFIG['dropout_rate'],
        activation_l1=KAN_CONFIG['activation_l1'],
        stochastic_depth_rate=PREPROCESSOR_CONFIG.get('stochastic_depth_rate', 0.0),
        seed=KAN_CONFIG['seed'],
        enable_kan_regularization=KAN_CONFIG.get('enable_kan_regularization', False),
        preprocessor_type=PREPROCESSOR_CONFIG.get('preprocessor_type', 'legacy_cnn'),
        stage_channels=PREPROCESSOR_CONFIG.get('stage_channels', None),
        se_reduction=PREPROCESSOR_CONFIG.get('se_reduction', 4),
        mbconv_expand_ratio=PREPROCESSOR_CONFIG.get('mbconv_expand_ratio', 2),
    )

def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    
    paths, seed = setup_experiment(args)
    model_dir = paths['model_dir']
    figure_dir = paths['figure_dir']
    analysis_dir = paths['analysis_dir']
    
    # Set device ('auto' -> cuda if available, otherwise cpu)
    device = resolve_device(args.device, args.gpu_index)
    
    print(f'Using device: {device}')
    
    # Show GPU info if using CUDA
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(device)}')
        print(f'CUDA Version: {torch.version.cuda}')
        print(f'GPU Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.2f} GB')
        if not torch.backends.cudnn.deterministic:
            torch.backends.cudnn.benchmark = True
    
    # Set precision - Encourage mixed precision for GPU
    precision = TRAINING_CONFIG['precision']
    if device.type == 'cuda' and precision == 'float32':
        print("Consider using mixed precision for better performance on GPU. Use --precision mixed")
    print(f'Using precision: {precision}')
    use_amp, scaler = initialize_amp(precision, device.type)

    # Data transformations
    train_transform = get_transforms(AUGMENTATION_CONFIG, is_training=True)
    val_transform = get_transforms(AUGMENTATION_CONFIG, is_training=False)
    
    # Load data
    train_dir = Path(DATASET_CONFIG['subset_dir']) / 'train'
    val_dir = Path(DATASET_CONFIG['subset_dir']) / 'val'
    
    if train_dir.exists() and val_dir.exists():
        # Load datasets with transformations
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
        
        # Calculate class weights for handling class imbalance
        class_weights = compute_class_weights(train_dataset)
        print(f"Class weights: {class_weights}")
        
        # Create data loaders with GPU-optimized settings
        num_workers = TRAINING_CONFIG['num_workers']
        print(f"Using {num_workers} workers for data loading")

        # When using GPU, we want to pin memory for faster data transfer
        pin_memory = device.type == 'cuda'
        # Use non-blocking transfers when possible for better performance with GPUs
        non_blocking = device.type == 'cuda'

        # Adjust prefetch factor for better utilization of workers with GPUs
        prefetch_factor = 2 if device.type == 'cuda' else None

        train_loader = DataLoader(
            train_dataset, 
            batch_size=TRAINING_CONFIG['batch_size'],
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=TRAINING_CONFIG['val_batch_size'],
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )
                       
        print(f"Training dataset: {len(train_dataset)} images")
        print(f"Validation dataset: {len(val_dataset)} images")
        print(f"Classes: {train_dataset.classes}")
    else:
        print(f"Directories not found: {train_dir} or {val_dir}")
        print("Please run prepare_dataset.py first.")
        sys.exit(1)
    
    # Create model with all regularization parameters
    model = build_model()
    model = model.to(device)
    
    # Optionally initialize from a checkpoint. Done BEFORE creating EMA so that the
    # EMA shadow weights start from the loaded weights (optimizer state is loaded below).
    resume_checkpoint = None
    if args.resume_from:
        if not os.path.exists(args.resume_from):
            print(f"Error: --resume_from checkpoint not found: {args.resume_from}")
            sys.exit(1)
        print(f'Resuming from checkpoint: {args.resume_from}')
        resume_checkpoint = torch.load(args.resume_from, map_location=device, weights_only=True)
        model.load_state_dict(resume_checkpoint['model_state_dict'])
        prev_acc = resume_checkpoint.get('val_acc', resume_checkpoint.get('accuracy'))
        print(f"Loaded model weights (epoch {resume_checkpoint.get('epoch', '?')}"
              + (f", val_acc {prev_acc:.2f}%" if prev_acc is not None else "") + ")")
    
    # Print model info
    param_counts = model.get_parameter_count()
    model_size_mb = model.get_model_size()
    
    print(f'Model information:')
    print(f'  Total parameters: {param_counts["total"]:,}')
    print(f'  Trainable parameters: {param_counts["trainable"]:,}')
    print(f'  Model size: {model_size_mb:.2f} MB')
    print(f'  CNN parameters: {param_counts["cnn"]:,} ({param_counts["cnn"]/param_counts["total"]*100:.1f}% of total)')
    print(f'  KAN parameters: {param_counts["kan"]:,} ({param_counts["kan"]/param_counts["total"]*100:.1f}% of total)')
    
    # Save model architecture summary
    with open(analysis_dir / 'model_architecture.txt', 'w') as f:
        f.write(f"KAN Image Classifier Architecture\n")
        f.write("="*50 + "\n\n")
        f.write(f"Preprocessor type: {PREPROCESSOR_CONFIG.get('preprocessor_type', 'legacy_cnn')}\n")
        f.write(f"Image size: {DATASET_CONFIG['img_size']}x{DATASET_CONFIG['img_size']}\n")
        f.write(f"Feature dimension: {KAN_CONFIG['feature_dim']}\n")
        f.write(f"KAN hidden dimensions: {KAN_CONFIG['hidden_dims']}\n")
        f.write(f"KAN grid points: {KAN_CONFIG['grid']}\n")
        f.write(f"KAN spline degree: {KAN_CONFIG['degree']}\n")
        f.write(f"Dropout rate: {KAN_CONFIG['dropout_rate']}\n")
        f.write(f"Activation L1: {KAN_CONFIG['activation_l1']}\n\n")
        f.write(f"Total parameters: {param_counts['total']:,}\n")
        f.write(f"Trainable parameters: {param_counts['trainable']:,}\n")
        f.write(f"Model size: {model_size_mb:.2f} MB\n")
        f.write(f"CNN parameters: {param_counts['cnn']:,} ({param_counts['cnn']/param_counts['total']*100:.1f}% of total)\n")
        f.write(f"KAN parameters: {param_counts['kan']:,} ({param_counts['kan']/param_counts['total']*100:.1f}% of total)\n")
    
    # Setup for MixUp and CutMix
    enable_mixup = TRAINING_CONFIG['enable_mixup'] and not args.disable_mixup
    enable_cutmix = TRAINING_CONFIG['enable_cutmix'] and not args.disable_mixup
    
    # Create MixUp/CutMix transform if enabled
    mixup_cutmix = None
    if enable_mixup or enable_cutmix:
        mixup_alpha = AUGMENTATION_CONFIG.get('mixup_alpha', 0.2) if enable_mixup else 0
        cutmix_alpha = AUGMENTATION_CONFIG.get('cutmix_alpha', 0.2) if enable_cutmix else 0
        mixup_prob = AUGMENTATION_CONFIG.get('mixup_prob', 0.5) if enable_mixup else 0
        cutmix_prob = AUGMENTATION_CONFIG.get('cutmix_prob', 0.5) if enable_cutmix else 0
        
        mixup_cutmix = MixUpCutMixTransform(
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            mixup_prob=mixup_prob,
            cutmix_prob=cutmix_prob
        )
        
        print(f"MixUp enabled: {enable_mixup}, alpha={mixup_alpha}")
        print(f"CutMix enabled: {enable_cutmix}, alpha={cutmix_alpha}")
    
    # Setup for EMA
    enable_ema = TRAINING_CONFIG.get('ema_decay', 0) > 0 and not args.disable_ema
    ema = None
    if enable_ema:
        ema = EMA(model, decay=TRAINING_CONFIG['ema_decay'], device=device)
        print(f"EMA enabled with decay {TRAINING_CONFIG['ema_decay']}")
    
    # Loss function with label smoothing if configured
    label_smoothing = TRAINING_CONFIG.get('label_smoothing', 0.0)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=label_smoothing
    )
    
    # Optimizer
    optimizer = get_optimizer(
        TRAINING_CONFIG['optimizer'],
        model.parameters(),
        TRAINING_CONFIG['learning_rate'],
        TRAINING_CONFIG['weight_decay']
    )
    
    if resume_checkpoint is not None and 'optimizer_state_dict' in resume_checkpoint:
        optimizer.load_state_dict(resume_checkpoint['optimizer_state_dict'])
        # Respect the (possibly overridden) learning rate of this run
        for group in optimizer.param_groups:
            group['lr'] = TRAINING_CONFIG['learning_rate']
            group['initial_lr'] = TRAINING_CONFIG['learning_rate']
        print('Loaded optimizer state from checkpoint')
    
    # Cross-validation setup
    n_folds = TRAINING_CONFIG.get('cross_validation_folds', 0)
    if args.cross_val:
        n_folds = max(5, n_folds)  # Use at least 5 folds for cross-validation
    
    if n_folds > 1 and resume_checkpoint is not None:
        print("Warning: --resume_from is ignored in cross-validation (models are re-initialized per fold)")
    
    if n_folds > 1:
        print(f"Starting {n_folds}-fold cross-validation...")
        # Initialize fold results
        fold_results = []
        
        # Separate validation dataset using val_transform (no training augmentations)
        cv_val_dataset = datasets.ImageFolder(train_dir, transform=val_transform)
        
        # Create K-fold cross-validator
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        
        # Convert dataset to numpy arrays for splitting
        X = np.array(train_dataset.samples)
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
            print(f"\n{'='*40}\nFold {fold+1}/{n_folds}\n{'='*40}")
            
            # Reset model for each fold
            model = build_model().to(device)
            
            # Reset optimizer and scheduler
            optimizer = get_optimizer(
                TRAINING_CONFIG['optimizer'],
                model.parameters(),
                TRAINING_CONFIG['learning_rate'],
                TRAINING_CONFIG['weight_decay']
            )
            
            # Create fold-specific dataloaders
            fold_train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
            fold_val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)
            
            fold_train_loader = DataLoader(
                train_dataset,
                batch_size=TRAINING_CONFIG['batch_size'],
                sampler=fold_train_sampler,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
            
            fold_val_loader = DataLoader(
                cv_val_dataset,
                batch_size=TRAINING_CONFIG['val_batch_size'],
                sampler=fold_val_sampler,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
            
            # Learning rate scheduler
            scheduler = get_scheduler(
                TRAINING_CONFIG['lr_scheduler'],
                optimizer,
                TRAINING_CONFIG['epochs'],
                steps_per_epoch=len(fold_train_loader),
                factor=TRAINING_CONFIG['lr_factor'],
                patience=TRAINING_CONFIG['lr_patience'],
                warmup_epochs=TRAINING_CONFIG.get('warmup_epochs', 0),
            )
            
            # Reset EMA if used
            if enable_ema:
                ema = EMA(model, decay=TRAINING_CONFIG['ema_decay'], device=device)
            
            # Train for this fold
            fold_best_val_acc = train_single_run(
                model=model,
                train_loader=fold_train_loader,
                val_loader=fold_val_loader,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                model_dir=model_dir / f"fold_{fold+1}",
                figure_dir=figure_dir / f"fold_{fold+1}",
                epochs=TRAINING_CONFIG['epochs'],
                patience=TRAINING_CONFIG['early_stopping_patience'],
                mixup_cutmix=mixup_cutmix,
                gradient_clip_val=TRAINING_CONFIG.get('gradient_clip_val', 0),
                ema=ema,
                use_amp=use_amp,
                scaler=scaler,
                fold=fold+1
            )
            
            fold_results.append(fold_best_val_acc)
            
        # Report cross-validation results
        print("\nCross-validation results:")
        for fold, acc in enumerate(fold_results):
            print(f"Fold {fold+1}: {acc:.2f}%")
        print(f"Mean accuracy: {np.mean(fold_results):.2f}%")
        print(f"Standard deviation: {np.std(fold_results):.2f}%")
        
        # Save cross-validation results
        cv_results = {
            'fold_accuracies': fold_results,
            'mean_accuracy': float(np.mean(fold_results)),
            'std_accuracy': float(np.std(fold_results))
        }
        
        with open(analysis_dir / 'cross_validation_results.json', 'w') as f:
            json.dump(cv_results, f, indent=2)
    else:
        # Standard single training run
        # Learning rate scheduler
        scheduler = get_scheduler(
            TRAINING_CONFIG['lr_scheduler'],
            optimizer,
            TRAINING_CONFIG['epochs'],
            steps_per_epoch=len(train_loader),
            factor=TRAINING_CONFIG['lr_factor'],
            patience=TRAINING_CONFIG['lr_patience'],
            warmup_epochs=TRAINING_CONFIG.get('warmup_epochs', 0),
        )
        
        best_val_acc = train_single_run(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            model_dir=model_dir,
            figure_dir=figure_dir,
            epochs=TRAINING_CONFIG['epochs'],
            patience=TRAINING_CONFIG['early_stopping_patience'],
            mixup_cutmix=mixup_cutmix,
            gradient_clip_val=TRAINING_CONFIG.get('gradient_clip_val', 0),
            ema=ema,
            use_amp=use_amp,
            scaler=scaler
        )
        
        print(f"Training complete! Best validation accuracy: {best_val_acc:.2f}%")

if __name__ == "__main__":
    main()