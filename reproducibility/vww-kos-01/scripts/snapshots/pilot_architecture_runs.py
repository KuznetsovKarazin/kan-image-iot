import os
import sys
import json
import time
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)
from kan import KAN

REPO_ROOT = Path("/home/dev/projects/StudyProjects/kan-image-iot")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import DATASET_CONFIG, AUGMENTATION_CONFIG, PREPROCESSOR_CONFIG, KAN_CONFIG
from models.kan_model import KANImageClassifier, ImagePreprocessor, RegularizedKAN, StochasticDepth
from train import EMA, MixUpCutMixTransform


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================================================
# Model Variants (all <= 155,000 total params, auto_save=False + .speed())
# =====================================================================

class AlignedImagePreprocessor(nn.Module):
    """Stage 1 ImagePreprocessor with ReLU replaced by BN + Tanh (and Dropout before BN+Tanh)."""
    def __init__(self, input_channels=3, output_features=64, conv_channels=(16, 24, 32),
                 kernel_size=3, pool_kernel_size=2, final_pool_size=4,
                 dropout_rate=0.05, stochastic_depth_rate=0.1):
        super().__init__()
        self.conv_layers = nn.ModuleList()
        in_c = input_channels
        n_blocks = len(conv_channels)
        for i, out_c in enumerate(conv_channels):
            sd_p = stochastic_depth_rate * i / (n_blocks - 1) if n_blocks > 1 else 0.0
            blk = [
                nn.Conv2d(in_c, out_c, kernel_size=kernel_size, stride=1, padding=kernel_size // 2),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ]
            if dropout_rate > 0:
                blk.append(nn.Dropout2d(dropout_rate))
            blk.append(nn.MaxPool2d(kernel_size=pool_kernel_size, stride=2))
            if stochastic_depth_rate > 0 and i < n_blocks - 1:
                blk.append(StochasticDepth(sd_p))
            self.conv_layers.append(nn.Sequential(*blk))
            in_c = out_c

        self.final_pool = nn.AdaptiveAvgPool2d((final_pool_size, final_pool_size))
        self.feature_size = conv_channels[-1] * final_pool_size * final_pool_size
        self.projection = nn.Sequential(
            nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
            nn.Linear(self.feature_size, output_features, bias=False),
            nn.BatchNorm1d(output_features),
            nn.Tanh(),
        )

    def forward(self, x):
        for blk in self.conv_layers:
            x = blk(x)
        x = self.final_pool(x)
        x = x.view(-1, self.feature_size)
        return self.projection(x)


class AlignedRegularizedKAN(nn.Module):
    """RegularizedKAN supporting optional inter-layer Tanh after BatchNorm1d so hidden KAN inputs stay in [-1, 1]."""
    def __init__(self, width, grid=5, degree=3, dropout_rate=0.05,
                 use_batchnorm=True, use_inter_tanh=False, activation_l1=1e-5,
                 seed=42, enable_kan_regularization=True):
        super().__init__()
        orig_width = [int(w) for w in width]
        self.orig_width = orig_width
        self.kan = KAN(width=list(orig_width), grid=grid, k=degree, seed=seed, auto_save=False)
        self.kan.speed()
        self.dropout_rate = dropout_rate
        self.use_batchnorm = use_batchnorm
        self.use_inter_tanh = use_inter_tanh
        self.activation_l1 = activation_l1
        self.enable_kan_regularization = bool(enable_kan_regularization)
        self.n_layers = len(orig_width) - 1

        if self.enable_kan_regularization and use_batchnorm:
            self.bn_layers = nn.ModuleList([
                nn.BatchNorm1d(orig_width[i + 1]) for i in range(len(orig_width) - 2)
            ])
        else:
            self.bn_layers = None

        if self.enable_kan_regularization and dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)
        else:
            self.dropout = None

        self.activations = []

    def _sync_kan_device(self):
        try:
            device = next(self.kan.parameters()).device
        except StopIteration:
            return
        self.kan.device = device
        if isinstance(getattr(self.kan, "input_id", None), torch.Tensor):
            self.kan.input_id = self.kan.input_id.to(device)
        for layer in list(self.kan.act_fun) + list(self.kan.symbolic_fun):
            layer.device = device

    def _apply(self, fn, *args, **kwargs):
        res = super()._apply(fn, *args, **kwargs)
        self._sync_kan_device()
        return res

    def to(self, *args, **kwargs):
        m = super().to(*args, **kwargs)
        self._sync_kan_device()
        return m

    def forward(self, x):
        self.activations = []
        collect = self.activation_l1 > 0 and self.training
        if not self.enable_kan_regularization:
            if collect:
                self.activations.append(x)
            x = self.kan(x)
            if collect:
                self.activations.append(x)
            return x

        kan = self.kan
        x = x[:, kan.input_id.long()]
        for l in range(kan.depth):
            x_num, _, _, _ = kan.act_fun[l](x)
            if kan.symbolic_enabled:
                x_sym, _ = kan.symbolic_fun[l](x)
            else:
                x_sym = 0.0
            x = x_num + x_sym
            x = kan.subnode_scale[l][None, :] * x + kan.subnode_bias[l][None, :]
            x = kan.node_scale[l][None, :] * x + kan.node_bias[l][None, :]
            if l < kan.depth - 1:
                if self.bn_layers is not None:
                    x = self.bn_layers[l](x)
                if self.use_inter_tanh:
                    x = torch.tanh(x)
                if self.dropout is not None:
                    x = self.dropout(x)
                if collect:
                    self.activations.append(x)
        if collect:
            self.activations.append(x)
        return x

    def get_activation_regularization(self):
        if self.activation_l1 <= 0 or not self.activations:
            return 0.0
        reg_loss = 0.0
        for act in self.activations[:-1]:
            reg_loss = reg_loss + torch.mean(torch.abs(act)) * self.activation_l1
        return reg_loss


class SEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        rc = max(8, c // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, rc, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(rc, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class MBConvSE(nn.Module):
    def __init__(self, cin, cout, stride=1, expand=2, se_r=4):
        super().__init__()
        mid = cin * expand
        self.use_res = (stride == 1 and cin == cout)
        layers = []
        if expand != 1:
            layers += [nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True)]
        layers += [
            nn.Conv2d(mid, mid, 3, stride=stride, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            SEBlock(mid, r=se_r),
            nn.Conv2d(mid, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


class DWSResSE(nn.Module):
    def __init__(self, cin, cout, stride=1, se_r=4):
        super().__init__()
        self.use_res = (stride == 1 and cin == cout)
        self.block = nn.Sequential(
            nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
            nn.BatchNorm2d(cin),
            nn.SiLU(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
            SEBlock(cout, r=se_r),
        )

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


class MicroDualPoolBackbone(nn.Module):
    def __init__(self, kind="mbconv", feat_dim=64, dropout_rate=0.05):
        super().__init__()
        if kind == "mbconv":
            self.stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.SiLU(inplace=True),
            )
            self.stages = nn.Sequential(
                MBConvSE(16, 16, stride=1, expand=2),
                MBConvSE(16, 24, stride=2, expand=2),
                MBConvSE(24, 24, stride=1, expand=2),
                MBConvSE(24, 40, stride=2, expand=2),
                MBConvSE(40, 40, stride=1, expand=2),
                MBConvSE(40, 64, stride=2, expand=2),
                MBConvSE(64, 96, stride=2, expand=2),
            )
            c_out = 96
        elif kind == "dwsres":
            self.stem = nn.Sequential(
                nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.SiLU(inplace=True),
            )
            self.stages = nn.Sequential(
                DWSResSE(24, 32, stride=2),
                DWSResSE(32, 32, stride=1),
                DWSResSE(32, 48, stride=2),
                DWSResSE(48, 48, stride=1),
                DWSResSE(48, 64, stride=2),
                DWSResSE(64, 64, stride=1),
                DWSResSE(64, 96, stride=2),
                DWSResSE(96, 128, stride=1),
            )
            c_out = 128
        else:
            raise ValueError(kind)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.proj = nn.Sequential(
            nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
            nn.Linear(c_out * 2, feat_dim, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.Tanh(),
        )

    def forward(self, x):
        h = self.stages(self.stem(x))
        p = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.proj(p)


class CompactDWSSE(nn.Module):
    def __init__(self, cin, cout, stride=1, use_se=False):
        super().__init__()
        layers = [
            nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
            nn.BatchNorm2d(cin),
            nn.SiLU(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        ]
        if use_se:
            layers.append(SEBlock(cout, r=4))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class FastParetoBackbone(nn.Module):
    """Low-dispatch 4/5-stage Conv+DWS-SE + DualPool backbone for <0.75 ms CPU batch=1 latency."""
    def __init__(self, arch="c5", feat_dim=32, proj_type="bn_silu", dropout_rate=0.05):
        super().__init__()
        if arch == "c5":
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.SiLU(inplace=True),
                CompactDWSSE(24, 48, stride=2, use_se=False),
                CompactDWSSE(48, 72, stride=2, use_se=False),
                CompactDWSSE(72, 112, stride=2, use_se=True),
            )
            c_out = 112
        elif arch == "c4":
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                CompactDWSSE(32, 64, stride=2, use_se=False),
                CompactDWSSE(64, 96, stride=2, use_se=True),
            )
            c_out = 96
        else:
            raise ValueError(arch)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        if proj_type == "bn_silu":
            self.proj = nn.Sequential(
                nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
                nn.Linear(c_out * 2, feat_dim, bias=False),
                nn.BatchNorm1d(feat_dim),
                nn.SiLU(inplace=True),
            )
        elif proj_type == "ln_tanh":
            self.proj = nn.Sequential(
                nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
                nn.Linear(c_out * 2, feat_dim, bias=False),
                nn.LayerNorm(feat_dim),
                nn.Tanh(),
            )
        else:
            raise ValueError(proj_type)

    def forward(self, x):
        h = self.cnn(x)
        p = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.proj(p)


class ResBasic(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(c, c, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(c, c, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.conv2(self.conv1(x)))


class FastResSEBackbone(nn.Module):
    """SIMD-friendly 3x3 Residual Conv stages + final SE + DualPool + BN+Tanh projection."""
    def __init__(self, channels=(16, 24, 36, 56), feat_dim=32, dropout_rate=0.05):
        super().__init__()
        c0, c1, c2, c3 = channels
        self.cnn = nn.Sequential(
            nn.Conv2d(3, c0, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
            nn.Conv2d(c0, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            ResBasic(c1),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            ResBasic(c2),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.SiLU(inplace=True),
            SEBlock(c3, r=4),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.proj = nn.Sequential(
            nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
            nn.Linear(c3 * 2, feat_dim, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.Tanh(),
        )

    def forward(self, x):
        h = self.cnn(x)
        p = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.proj(p)


class PilotKANClassifier(nn.Module):
    def __init__(self, preprocessor, kan_head):
        super().__init__()
        self.preprocessor = preprocessor
        self.kan = kan_head

    def forward(self, x):
        return self.kan(self.preprocessor(x))

    def get_activation_regularization(self):
        if hasattr(self.kan, "get_activation_regularization"):
            return self.kan.get_activation_regularization()
        return 0.0

    def get_param_breakdown(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        non_trainable = total - trainable
        cnn_p = sum(p.numel() for p in self.preprocessor.parameters())
        kan_p = sum(p.numel() for p in self.kan.parameters())
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "non_trainable_params": int(non_trainable),
            "cnn_params": int(cnn_p),
            "kan_params": int(kan_p),
            "fp32_kib": float(total * 4 / 1024.0),
            "fp32_kb": float(total * 4 / 1000.0),
            "fp32_mib": float(total * 4 / 1048576.0),
            "fp32_mb": float(total * 4 / 1e6),
        }


# =====================================================================
# Evaluation, Spline In-Grid Audit & CPU Latency
# =====================================================================

def compute_val_metrics(model, val_loader, device):
    model.eval()
    crit_ls = nn.CrossEntropyLoss(label_smoothing=0.1)
    crit_raw = nn.CrossEntropyLoss(label_smoothing=0.0)
    loss_ls_sum = 0.0
    loss_raw_sum = 0.0
    n_total = 0
    probs_all = []
    targets_all = []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            bs = x.size(0)
            loss_ls_sum += float(crit_ls(logits, y).item()) * bs
            loss_raw_sum += float(crit_raw(logits, y).item()) * bs
            n_total += bs
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs_all.append(probs)
            targets_all.append(y.cpu().numpy())

    y_true = np.concatenate(targets_all)
    p_person = np.concatenate(probs_all)

    preds_05 = (p_person >= 0.5).astype(np.int64)
    precisions, recalls, thresholds = precision_recall_curve(y_true, p_person)
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    best_thresh = float(thresholds[best_idx])
    preds_opt = (p_person >= best_thresh).astype(np.int64)

    return {
        "val_ce_loss_ls01": float(loss_ls_sum / n_total),
        "val_ce_loss_raw": float(loss_raw_sum / n_total),
        "val_acc_05": float(accuracy_score(y_true, preds_05)),
        "val_person_prec_05": float(precision_score(y_true, preds_05, zero_division=0)),
        "val_person_rec_05": float(recall_score(y_true, preds_05, zero_division=0)),
        "val_person_f1_05": float(f1_score(y_true, preds_05, zero_division=0)),
        "val_f1_opt_threshold": best_thresh,
        "val_acc_f1opt": float(accuracy_score(y_true, preds_opt)),
        "val_person_prec_f1opt": float(precision_score(y_true, preds_opt, zero_division=0)),
        "val_person_rec_f1opt": float(recall_score(y_true, preds_opt, zero_division=0)),
        "val_person_f1_f1opt": float(f1_score(y_true, preds_opt, zero_division=0)),
        "val_roc_auc": float(roc_auc_score(y_true, p_person)),
        "val_pr_auc": float(average_precision_score(y_true, p_person)),
    }


def measure_kan_spline_in_grid(model, val_loader, device):
    """Measure % of activations in [-1, 1] entering every KAN layer l=0..D-1 on val."""
    model.eval()
    kan_mod = model.kan
    kan = kan_mod.kan
    in_bounds = [0 for _ in range(kan.depth)]
    totals = [0 for _ in range(kan.depth)]
    zeros = [0 for _ in range(kan.depth)]

    use_reg = getattr(kan_mod, "enable_kan_regularization", False)
    use_inter_tanh = getattr(kan_mod, "use_inter_tanh", False)

    with torch.no_grad():
        for imgs, _ in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            x = model.preprocessor(imgs)
            x = x[:, kan.input_id.long()]
            for l in range(kan.depth):
                in_bounds[l] += int(((x >= -1.0) & (x <= 1.0)).sum().item())
                zeros[l] += int((x == 0.0).sum().item())
                totals[l] += int(x.numel())

                x_num, _, _, _ = kan.act_fun[l](x)
                if kan.symbolic_enabled:
                    x_sym, _ = kan.symbolic_fun[l](x)
                else:
                    x_sym = 0.0
                x = x_num + x_sym
                x = kan.subnode_scale[l][None, :] * x + kan.subnode_bias[l][None, :]
                x = kan.node_scale[l][None, :] * x + kan.node_bias[l][None, :]
                if use_reg and l < kan.depth - 1:
                    if getattr(kan_mod, "bn_layers", None) is not None:
                        x = kan_mod.bn_layers[l](x)
                    if use_inter_tanh:
                        x = torch.tanh(x)
                    if getattr(kan_mod, "dropout", None) is not None:
                        x = kan_mod.dropout(x)

    res = {}
    for l in range(kan.depth):
        res[f"layer_{l}"] = {
            "pct_in_neg1_pos1": float(100.0 * in_bounds[l] / totals[l]),
            "pct_eq_0": float(100.0 * zeros[l] / totals[l]),
        }
    return res


def _bench_module_ms(mod, dummy, warmup=30, iters=200):
    ts = []
    with torch.inference_mode():
        for _ in range(warmup):
            _ = mod(dummy)
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = mod(dummy)
            t1 = time.perf_counter()
            ts.append((t1 - t0) * 1000.0)
    return np.asarray(ts, dtype=np.float64)


def measure_cpu_latency(model, img_size=128):
    """Exact Stage 1 protocol: AMD Ryzen 7 7700, 8 threads, eval, inference_mode, 30 warmup + 200 iters."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(8)
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    arr = _bench_module_ms(model_cpu, dummy)
    cnn_arr = _bench_module_ms(model_cpu.preprocessor, dummy)
    with torch.inference_mode():
        feat = model_cpu.preprocessor(dummy)
    kan_arr = _bench_module_ms(model_cpu.kan, feat)
    torch.set_num_threads(prev_threads)
    return {
        "threads": 8,
        "img_size": img_size,
        "batch_size": 1,
        "n_warmup": 30,
        "n_iters": 200,
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "cnn_mean_ms": float(np.mean(cnn_arr)),
        "cnn_p50_ms": float(np.percentile(cnn_arr, 50)),
        "kan_mean_ms": float(np.mean(kan_arr)),
        "kan_p50_ms": float(np.percentile(kan_arr, 50)),
    }


# =====================================================================
# Data & Pilot Definitions
# =====================================================================

def build_transforms(img_size=128, aug_regime="stage1"):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if aug_regime == "stage1":
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            norm,
            transforms.RandomErasing(p=0.05, scale=(0.02, 0.1)),
        ])
    elif aug_regime == "vww_strong":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            norm,
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
        ])
    elif aug_regime == "vww_mild":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.01),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            norm,
            transforms.RandomErasing(p=0.05, scale=(0.02, 0.1)),
        ])
    else:
        raise ValueError(aug_regime)

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, val_tf


def build_pilot_spec(name):
    specs = {
        "control_baseline_5ep": {
            "desc": "Stage 1 Baseline (conv=[16,24,32], ReLU, KAN [64,32,24,16,2], reg=False)",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_a1_tanh_basekan": {
            "desc": "Baseline CNN + BN+Tanh input alignment + KAN [64,32,24,16,2] (reg=False)",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_a1b_tanh_compactkan": {
            "desc": "Baseline CNN + BN+Tanh input alignment + KAN [64,24,16,8,2] (reg=False)",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_a2_regkan_bn": {
            "desc": "Baseline CNN + BN+Tanh + RegularizedKAN [64,32,24,16,2] (inter-layer BN+Dropout, reg=True)",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_a2b_regkan_bntanh": {
            "desc": "Baseline CNN + BN+Tanh + AlignedRegKAN [64,32,24,16,2] (inter-layer BN+Tanh+Dropout, reg=True)",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_b1_mbconv_se_dualpool": {
            "desc": "5-stage MBConv-SE (16->24->40->64->96) + DualPool + BN+Tanh + KAN [64,24,16,8,2] (reg=False)",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_b2_dwsres_se_dualpool": {
            "desc": "5-stage DWSRes-SE (24->32->48->64->96->128) + DualPool + BN+Tanh + KAN [64,24,16,8,2] (reg=False)",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_b3_dwsres_se_basekan": {
            "desc": "5-stage DWSRes-SE (24->32->48->64->96->128) + DualPool + BN+Tanh + KAN [64,32,24,16,2] (reg=False)",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_c1_mbconv_vwwaug_onecycle_128": {
            "desc": "5-stage MBConv-SE + DualPool + KAN [64,24,16,8,2] + VWW strong aug (RRC+ColorJitter+Grayscale) + OneCycleLR(3e-3)",
            "img_size": 128,
            "aug_regime": "vww_strong",
            "scheduler": "onecycle",
            "lr": 0.003,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_c2_mbconv_img160": {
            "desc": "5-stage MBConv-SE + DualPool + KAN [64,24,16,8,2] @ img_size=160 (zero extra params, stage1 aug + cosine)",
            "img_size": 160,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_p1_fastpareto_c5_silu_32_16_2": {
            "desc": "Compact CPU-Pareto 5-stage Conv+DWS-SE (16->24->48->72->112) + DualPool + BN+SiLU + KAN [32,16,2]",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_p2_fastpareto_c4_lntanh_48_16_2": {
            "desc": "Compact CPU-Pareto 4-stage Conv+DWS-SE (16->32->64->96) + DualPool + LN+Tanh + KAN [48,16,2]",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_p3_fastpareto_c5_silu_onecycle": {
            "desc": "Compact CPU-Pareto 5-stage Conv+DWS-SE + BN+SiLU + KAN [32,16,2] + VWW mild aug + OneCycleLR(3e-3)",
            "img_size": 128,
            "aug_regime": "vww_mild",
            "scheduler": "onecycle",
            "lr": 0.003,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_p4_fastres_se_32_12_2": {
            "desc": "FastRes-SE (16->24[Res]->36[Res]->56+SE) + DualPool(112) + BN+Tanh + KAN [32,12,2]",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
        "pilot_p5_fastres_se_48_16_2": {
            "desc": "FastRes-SE (16->32[Res]->48[Res]->80+SE) + DualPool(160) + BN+Tanh + KAN [48,16,2]",
            "img_size": 128,
            "aug_regime": "stage1",
            "scheduler": "cosine",
            "lr": 0.002,
            "wd": 1e-5,
            "mixup_cutmix": False,
        },
    }
    return specs[name]


def build_pilot_model(name):
    if name == "control_baseline_5ep":
        model = KANImageClassifier(
            input_channels=3,
            img_size=128,
            num_classes=2,
            feature_dim=64,
            kan_hidden_dims=[32, 24, 16],
            kan_grid=5,
            kan_degree=3,
            conv_channels=[16, 24, 32],
            use_batch_norm=True,
            dropout_rate=0.05,
            activation_l1=1e-5,
            stochastic_depth_rate=0.1,
            seed=42,
            kernel_size=3,
            enable_kan_regularization=False,
        )
        # Attach uniform param breakdown helper
        def _bd():
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            cnn_p = sum(p.numel() for p in model.preprocessor.parameters())
            kan_p = sum(p.numel() for p in model.kan.parameters())
            return {
                "total_params": int(total),
                "trainable_params": int(trainable),
                "non_trainable_params": int(total - trainable),
                "cnn_params": int(cnn_p),
                "kan_params": int(kan_p),
                "fp32_kib": float(total * 4 / 1024.0),
                "fp32_kb": float(total * 4 / 1000.0),
                "fp32_mib": float(total * 4 / 1048576.0),
                "fp32_mb": float(total * 4 / 1e6),
            }
        model.get_param_breakdown = _bd
        return model

    if name == "pilot_a1_tanh_basekan":
        pre = AlignedImagePreprocessor()
        kan = AlignedRegularizedKAN([64, 32, 24, 16, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    if name == "pilot_a1b_tanh_compactkan":
        pre = AlignedImagePreprocessor()
        kan = AlignedRegularizedKAN([64, 24, 16, 8, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    if name == "pilot_a2_regkan_bn":
        pre = AlignedImagePreprocessor()
        kan = AlignedRegularizedKAN([64, 32, 24, 16, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=True, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=True)
        return PilotKANClassifier(pre, kan)

    if name == "pilot_a2b_regkan_bntanh":
        pre = AlignedImagePreprocessor()
        kan = AlignedRegularizedKAN([64, 32, 24, 16, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=True, use_inter_tanh=True, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=True)
        return PilotKANClassifier(pre, kan)

    if name in ("pilot_b1_mbconv_se_dualpool", "pilot_c1_mbconv_vwwaug_onecycle_128", "pilot_c2_mbconv_img160"):
        pre = MicroDualPoolBackbone(kind="mbconv", feat_dim=64, dropout_rate=0.05)
        kan = AlignedRegularizedKAN([64, 24, 16, 8, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    if name in ("pilot_p1_fastpareto_c5_silu_32_16_2", "pilot_p3_fastpareto_c5_silu_onecycle"):
        pre = FastParetoBackbone(arch="c5", feat_dim=32, proj_type="bn_silu", dropout_rate=0.05)
        kan = AlignedRegularizedKAN([32, 16, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    if name == "pilot_p2_fastpareto_c4_lntanh_48_16_2":
        pre = FastParetoBackbone(arch="c4", feat_dim=48, proj_type="ln_tanh", dropout_rate=0.05)
        kan = AlignedRegularizedKAN([48, 16, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    if name == "pilot_p4_fastres_se_32_12_2":
        pre = FastResSEBackbone(channels=(16, 24, 36, 56), feat_dim=32, dropout_rate=0.05)
        kan = AlignedRegularizedKAN([32, 12, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    if name == "pilot_p5_fastres_se_48_16_2":
        pre = FastResSEBackbone(channels=(16, 32, 48, 80), feat_dim=48, dropout_rate=0.05)
        kan = AlignedRegularizedKAN([48, 16, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    if name == "pilot_b2_dwsres_se_dualpool":
        pre = MicroDualPoolBackbone(kind="dwsres", feat_dim=64, dropout_rate=0.05)
        kan = AlignedRegularizedKAN([64, 24, 16, 8, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    if name == "pilot_b3_dwsres_se_basekan":
        pre = MicroDualPoolBackbone(kind="dwsres", feat_dim=64, dropout_rate=0.05)
        kan = AlignedRegularizedKAN([64, 32, 24, 16, 2], grid=5, degree=3, dropout_rate=0.05,
                                    use_batchnorm=False, use_inter_tanh=False, activation_l1=1e-5,
                                    seed=42, enable_kan_regularization=False)
        return PilotKANClassifier(pre, kan)

    raise ValueError(f"Unknown pilot: {name}")


def run_pilot(name, device, epochs=5, batch_size=64, num_workers=8):
    spec = build_pilot_spec(name)
    print(f"\n{'='*70}\nRunning pilot: {name}\n  {spec['desc']}\n{'='*70}")
    seed_everything(42)
    # Use cudnn benchmark for fast training while keeping seed deterministic
    torch.backends.cudnn.benchmark = True

    model = build_pilot_model(name).to(device)
    param_info = model.get_param_breakdown()
    print(f"Params: total={param_info['total_params']:,} (cnn={param_info['cnn_params']:,}, kan={param_info['kan_params']:,}, {param_info['fp32_kb']:.1f} kB)")
    assert param_info["total_params"] <= 155000, f"Budget exceeded: {param_info['total_params']}"

    train_tf, val_tf = build_transforms(img_size=spec["img_size"], aug_regime=spec["aug_regime"])
    train_dir = Path(DATASET_CONFIG["subset_dir"]) / "train"
    val_dir = Path(DATASET_CONFIG["subset_dir"]) / "val"
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
    assert len(train_ds) == 100000 and len(val_ds) == 4830

    g = torch.Generator()
    g.manual_seed(42)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=g,
        num_workers=num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=4
    )
    val_loader = DataLoader(
        val_ds, batch_size=128, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec["wd"])
    if spec["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        step_per_batch = False
    elif spec["scheduler"] == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=spec["lr"], epochs=epochs, steps_per_epoch=len(train_loader),
            pct_start=0.2, div_factor=10.0, final_div_factor=100.0
        )
        step_per_batch = True
    else:
        raise ValueError(spec["scheduler"])

    ema = EMA(model, decay=0.99, device=device)

    epoch_times = []
    history = []
    best_raw_acc = -1.0
    best_ema_acc = -1.0
    best_raw_record = None
    best_ema_record = None
    best_raw_state = None
    best_ema_state = None

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if hasattr(model, "get_activation_regularization"):
                loss = loss + model.get_activation_regularization()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step_per_batch:
                scheduler.step()
            ema.update()

            bs = inputs.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int(outputs.argmax(dim=1).eq(targets).sum().item())
            tr_total += bs

        if not step_per_batch:
            scheduler.step()

        torch.cuda.synchronize(device)
        ep_time = time.perf_counter() - t0
        epoch_times.append(ep_time)

        raw_metrics = compute_val_metrics(model, val_loader, device)
        ema.apply_shadow()
        ema_metrics = compute_val_metrics(model, val_loader, device)
        ema.restore()

        rec = {
            "epoch": ep,
            "train_loss": float(tr_loss_sum / tr_total),
            "train_acc": float(tr_correct / tr_total),
            "epoch_time_s": float(ep_time),
            "lr_end": float(optimizer.param_groups[0]["lr"]),
            "raw": raw_metrics,
            "ema": ema_metrics,
        }
        history.append(rec)

        print(
            f"  Ep {ep}/{epochs} ({ep_time:.1f}s) | tr_acc={rec['train_acc']*100:.2f}% | "
            f"RAW val_acc={raw_metrics['val_acc_05']*100:.2f}% AUC={raw_metrics['val_roc_auc']:.4f} F1opt={raw_metrics['val_person_f1_f1opt']:.4f} | "
            f"EMA val_acc={ema_metrics['val_acc_05']*100:.2f}% AUC={ema_metrics['val_roc_auc']:.4f} F1opt={ema_metrics['val_person_f1_f1opt']:.4f}"
        )

        if raw_metrics["val_acc_05"] > best_raw_acc:
            best_raw_acc = raw_metrics["val_acc_05"]
            best_raw_record = {"epoch": ep, **raw_metrics}
            best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ema_metrics["val_acc_05"] > best_ema_acc:
            best_ema_acc = ema_metrics["val_acc_05"]
            best_ema_record = {"epoch": ep, **ema_metrics}
            ema.apply_shadow()
            best_ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema.restore()

    # Load overall best weights (by val_acc_05 between best_raw and best_ema) for spline audit
    if best_ema_acc >= best_raw_acc:
        best_overall_source = "ema"
        best_overall = best_ema_record
        model.load_state_dict({k: v.to(device) for k, v in best_ema_state.items()})
    else:
        best_overall_source = "raw"
        best_overall = best_raw_record
        model.load_state_dict({k: v.to(device) for k, v in best_raw_state.items()})

    spline_in_grid = measure_kan_spline_in_grid(model, val_loader, device)
    print("  Spline in-grid [-1,1] ratios:", {k: f"{v['pct_in_neg1_pos1']:.2f}%" for k, v in spline_in_grid.items()})

    # Shut down persistent workers cleanly
    del train_loader, val_loader

    cpu_lat = measure_cpu_latency(model, img_size=spec["img_size"])
    print(f"  CPU batch=1 latency ({spec['img_size']}x{spec['img_size']}): mean={cpu_lat['mean_ms']:.3f} ms, p50={cpu_lat['p50_ms']:.3f} ms, p95={cpu_lat['p95_ms']:.3f} ms")

    del model
    torch.cuda.empty_cache()

    return {
        "name": name,
        "spec": spec,
        "params": param_info,
        "gpu_training": {
            "device": torch.cuda.get_device_name(device),
            "epochs": epochs,
            "epoch_times_s": [float(t) for t in epoch_times],
            "avg_epoch_time_s": float(np.mean(epoch_times)),
            "total_train_time_s": float(np.sum(epoch_times)),
        },
        "best_raw": best_raw_record,
        "best_ema": best_ema_record,
        "best_overall": {
            "source": best_overall_source,
            **best_overall,
        },
        "epoch_5_raw": history[-1]["raw"],
        "epoch_5_ema": history[-1]["ema"],
        "spline_in_grid_val": spline_in_grid,
        "cpu_latency_batch1": cpu_lat,
        "history": history,
    }


def _rf(obj, nd=4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _rf(v, 6 if ("auc" in k or "threshold" in k or "loss" in k) else nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rf(x, nd) for x in obj]
    return obj


def build_compact_summary(all_results):
    """Build compact indent=2 self-contained summary JSON (without history) with Task 1 + Task 2."""
    t1_path = REPO_ROOT / "experiment_data/stage3_research/task1_diagnostics.json"
    t1_summary = None
    if t1_path.exists():
        with open(t1_path, "r") as f:
            t1 = json.load(f)
        t1_summary = {
            "checkpoint": t1["checkpoint"],
            "val_parity": _rf(t1["val_parity"], 6),
            "kan_layer_input_stats_val": {
                k: {kk: round(vv, 3) for kk, vv in v.items() if kk in ("pct_eq_0", "pct_in_neg1_pos1", "pct_lt_neg1", "pct_gt_pos1", "pct_outside_neg2p2_pos2p2", "mean", "std", "min", "max")}
                for k, v in t1["kan_layer_input_stats_val"].items()
            },
            "frozen_head_comparison": {
                k: {
                    "feature_space": v.get("feature_space"),
                    "total_params": v.get("total_params"),
                    "best_C": v.get("best_C"),
                    "best_epoch_by_auc": v.get("best_epoch_by_auc"),
                    "metrics": _rf(v.get("metrics") or v.get("best_metrics"), 4),
                }
                for k, v in t1["frozen_head_comparison"].items()
            },
        }

    compact_pilots = {}
    for pname, pdata in all_results.get("pilots", {}).items():
        compact_pilots[pname] = {
            "spec": pdata["spec"],
            "params": _rf(pdata["params"], 3),
            "gpu_avg_epoch_time_s": round(pdata["gpu_training"]["avg_epoch_time_s"], 2),
            "best_overall": _rf(pdata["best_overall"], 4),
            "epoch_5_raw": _rf(pdata["epoch_5_raw"], 4),
            "epoch_5_ema": _rf(pdata["epoch_5_ema"], 4),
            "spline_in_grid_val": {k: round(v["pct_in_neg1_pos1"], 2) for k, v in pdata["spline_in_grid_val"].items()},
            "cpu_latency_batch1": _rf(pdata["cpu_latency_batch1"], 3),
        }

    return {
        "protocol": all_results["protocol"],
        "full_results_file": "experiment_data/stage3_research/pilot_results_full.json",
        "task1_diagnostics": t1_summary,
        "pilots": compact_pilots,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilots", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    full_path = REPO_ROOT / "experiment_data/stage3_research/pilot_results_full.json"
    compact_path = REPO_ROOT / "experiment_data/stage3_research/pilot_results.json"

    load_src = full_path if full_path.exists() else (compact_path if compact_path.exists() else None)
    if load_src is not None:
        with open(load_src, "r") as f:
            all_results = json.load(f)
    else:
        all_results = {
            "protocol": {
                "seed": 42,
                "precision": "float32",
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "train_split": "data/processed/vww_subset/train (100,000)",
                "val_split": "data/processed/vww_subset/val (4,830)",
                "ema_decay": 0.99,
                "param_budget_max": 155000,
                "hardware": {
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    "cpu_threads_bench": 8,
                },
            },
            "pilots": {},
        }

    for pname in args.pilots:
        res = run_pilot(pname, device, epochs=args.epochs, batch_size=args.batch_size, num_workers=args.num_workers)
        all_results["pilots"][pname] = res
        with open(full_path, "w") as f:
            json.dump(all_results, f, indent=2)
        compact = build_compact_summary(all_results)
        with open(compact_path, "w") as f:
            json.dump(compact, f, indent=2)
        print(f"Saved {pname} -> {full_path} & compact {compact_path} ({compact_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
