"""Independent, inference-only PyTorch reader for the six selected VWW-KOS-01 best checkpoints.

Architecture and tensor layout follow Vitalii Kosolapov's PR 6 at 968c91ec.
The trainable parameters come entirely from the referenced release. No training
code, pykan runtime, CUDA or upstream repository modules are imported.
"""

import hashlib
from pathlib import Path

import torch
from torch import nn

WEIGHTS = {
    "H3_KAN_s43": "58026b29d7a1d172ffab88afddf96ba75b307e4c7e67188fde7d9f5c9143e766",
    "H3_KAN_s44": "18e4ff8698d3539c18bb68cf5a45c4692dc37ce1fbcbe92d4c30138c64c1be33",
    "H1_KAN": "d53748b033ff09d5dc3450c2892d50aade666368ed2644e4cbd60777c1455598",
    "H1_MLP": "dd87b4fc37616261092f351f564a25db0f631f42283a5e7b40f72efd558b0c4f",
    "H3_KAN": "a8e4b6a3ac1f6c8d198c02b3cf091ded9da2cbcea6ec1eb08faeed790f64bba6",
    "H3_MLP": "562ee335894da994f35c56f7bfe3cd09fce36150991bfd005adb6c6fcfbbe9b0",
}


def conv(i, o, s=1, k=3, g=1):
    return [
        nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False),
        nn.BatchNorm2d(o),
        nn.SiLU(),
    ]


class Reweight(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(n, n // 4, 1),
            nn.SiLU(),
            nn.Conv2d(n // 4, n, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.conv1 = nn.Sequential(*conv(n, n))
        self.conv2 = nn.Sequential(*conv(n, n)[:2])
        self.relu = nn.SiLU()

    def forward(self, x):
        return self.relu(x + self.conv2(self.conv1(x)))


class Inverted(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.skip = i == o
        w = 2 * i
        self.block = nn.Sequential(
            *conv(i, w, k=1),
            *conv(w, w, 1 if self.skip else 2, g=w),
            Reweight(w),
            *conv(w, o, k=1)[:2],
        )

    def forward(self, x):
        h = self.block(x)
        return x + h if self.skip else h


class Features(nn.Module):
    def __init__(self, wide):
        super().__init__()
        self.wide = wide
        if wide:
            self.stem = nn.Sequential(*conv(3, 16, 2))
            dims = [16, 16, 24, 24, 40, 40, 64, 96]
            self.stages = nn.Sequential(
                *(Inverted(i, o) for i, o in zip(dims, dims[1:]))
            )
            channels, features = 96, 64
        else:
            self.cnn = nn.Sequential(
                *conv(3, 16, 2),
                *conv(16, 24, 2),
                Residual(24),
                *conv(24, 36, 2),
                Residual(36),
                *conv(36, 56, 2),
                Reweight(56),
            )
            channels, features = 56, 32
        self.mean = nn.AdaptiveAvgPool2d(1)
        self.peak = nn.AdaptiveMaxPool2d(1)
        self.projection = nn.Sequential(
            nn.Dropout(0.05),
            nn.Linear(2 * channels, features, bias=False),
            nn.BatchNorm1d(features),
            nn.Tanh(),
        )

    def forward(self, x):
        h = self.stages(self.stem(x)) if self.wide else self.cnn(x)
        z = torch.cat((self.mean(h).flatten(1), self.peak(h).flatten(1)), dim=1)
        return self.projection(z)


class CubicEdges(nn.Module):
    """Fixed additive KAN with strictly ordered knots, no symbolic edges."""

    def __init__(self, state, index):
        super().__init__()

        def take(name):
            return state.pop("kan.kan." + name)

        for key in ["mask", "coef", "grid", "scale_base", "scale_sp"]:
            self.register_buffer(key, take(f"act_fun.{index}.{key}"))
        if (
            torch.any(self.grid.diff() <= 0)
            or self.grid.size(1) != self.coef.size(2) + 4
        ):
            raise ValueError("Expected simple cubic knots")
        if torch.count_nonzero(take(f"symbolic_fun.{index}.mask")):
            raise ValueError("Symbolic terms out of scope")
        take(f"symbolic_fun.{index}.affine")
        for level in ("node", "subnode"):
            for key, expected in [("scale", 1), ("bias", 0)]:
                if not torch.all(take(f"{level}_{key}_{index}") == expected):
                    raise ValueError("Non-identity affine term")

    def forward(self, x):
        z = x.unsqueeze(-1)
        k = self.grid
        b = ((z >= k[:, :-1]) & (z < k[:, 1:])).to(x.dtype)
        for degree in (1, 2, 3):
            n = b.size(-1) - 1
            left = (z - k[:, :n]) / (k[:, degree : degree + n] - k[:, :n])
            right = (k[:, degree + 1 :] - z) / (k[:, degree + 1 :] - k[:, 1 : n + 1])
            b = left * b[:, :, :n] + right * b[:, :, 1:]
        spline = torch.einsum("bik,iok->bio", b, self.coef)
        base = torch.nn.functional.silu(x).unsqueeze(-1)
        return ((base * self.scale_base + spline * self.scale_sp) * self.mask).sum(
            dim=1
        )


def load(name, root):
    model, _, seed = name.partition("_s")
    path = (
        Path(root)
        / (model.replace("_KAN", "").lower() + "_seed" + (seed or "42"))
        / "kan_person_detector_best.pt"
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS[name]:
        raise ValueError(f"Unrecognized checkpoint for {name}")
    state = dict(
        torch.load(path, weights_only=True, map_location="cpu")["model_state_dict"]
    )
    wide = name.startswith("H3")
    body = Features(wide)

    def load_part(module, prefix):
        module.load_state_dict(
            {
                k[len(prefix) :]: state.pop(k)
                for k in list(state)
                if k.startswith(prefix)
            },
            strict=True,
        )

    load_part(body, "preprocessor.")
    if name.endswith("_MLP"):
        n, h = (64, 267) if wide else (32, 203)
        head = nn.Sequential(nn.Linear(n, h), nn.SiLU(), nn.Linear(h, 2))
        load_part(head, "head.net.")
    else:
        head = nn.Sequential(CubicEdges(state, 0), CubicEdges(state, 1))
    if state:
        raise ValueError(f"Unconsumed tensors {list(state)}")
    return body.eval(), head.eval()
