"""Export only the pinned VWW-KOS-01 H3-MLP seed-42 checkpoint, without pickle or PyTorch."""

import argparse
import hashlib
import io
import math
import struct
import zipfile
from pathlib import Path

CHECKPOINT_SHA256 = "562ee335894da994f35c56f7bfe3cd09fce36150991bfd005adb6c6fcfbbe9b0"
DIMS = [16, 16, 24, 24, 40, 40, 64, 96]
ROOT = "kan_person_detector_best/"


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def cfloat(x):
    if not math.isfinite(x):
        raise ValueError("Non-finite model parameter")
    token = format(f32(x), ".9g")
    if "." not in token and "e" not in token:
        token += ".0"
    return token + "f"


def export(checkpoint, out):
    content = checkpoint.read_bytes()
    if hashlib.sha256(content).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(
            "Wrong checkpoint. Expected H3-MLP seed 42 best, SHA-256 "
            + CHECKPOINT_SHA256
        )
    # This fixed file stores the 170 model tensors at indices 0..169 as
    # contiguous little-endian arrays. Matching digest is mandatory.
    z = zipfile.ZipFile(io.BytesIO(content))
    if z.read(ROOT + "byteorder") != b"little":
        raise ValueError("Wrong endianness")
    lines = [
        "// Generated locally from H3-MLP 42 (VWW-KOS-01, Vitalii Kosolapov).",
        "// Source SHA-256 " + CHECKPOINT_SHA256,
        "#pragma once",
    ]
    nwords = 0

    def get(i, n):
        return struct.unpack(f"<{n}f", z.read(ROOT + "data/" + str(i)))

    def emit(name, values):
        nonlocal nwords
        data = list(values)
        nwords += len(data)
        lines.append("static const float " + name + "[] = {")
        for j in range(0, len(data), 8):
            lines.append("  " + ", ".join(cfloat(v) for v in data[j : j + 8]) + ",")
        lines.append("};")
        return name

    def bn(name, i, n_in, n_out):
        # Record the filter matrix as trained and evaluate BN in affine form.
        weight = emit(name + "_w", get(i, n_in * n_out))
        g, b, mean, var = (get(i + k, n_out) for k in (1, 2, 3, 4))
        scales = [f32(x / math.sqrt(y + 1.0e-5)) for x, y in zip(g, var)]
        scale = emit(name + "_a", scales)
        bias = emit(name + "_b", [x - y * s for x, y, s in zip(b, mean, scales)])
        return "{" + ", ".join([weight, scale, bias]) + "}"

    def dense(name, i, n_in, n_out):
        weight = emit(name + "_w", get(i, n_in * n_out))
        bias = emit(name + "_b", get(i + 1, n_out))
        return "{" + weight + ", " + bias + "}"

    rgb = []
    for mu, sd in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)):
        rgb.extend(f32(f32(f32(v / 255.0) - f32(mu)) / f32(sd)) for v in range(256))
    emit("rgb_table", rgb)
    first = bn("stem", 0, 27, 16)
    blocks = []
    for j, (n, m) in enumerate(zip(DIMS, DIMS[1:])):
        key = "B" + str(j)
        off = 6 + 22 * j
        e = 2 * n
        exp = bn(key + "x", off, n, e)
        dw = bn(key + "d", off + 6, 9, e)
        down = dense(key + "sq", off + 12, e, e // 4)
        up = dense(key + "ex", off + 14, e // 4, e)
        proj = bn(key + "p", off + 16, e, m)
        blocks.append(
            "  {" + ", ".join([str(n), str(m), exp, dw, down, up, proj]) + "},"
        )
    projection = bn("projection", 160, 192, 64)
    hidden = dense("hidden", 166, 64, 267)
    output = dense("output", 168, 267, 2)
    lines += [
        "static const Affine stem = " + first + ";",
        "static const Block blocks[7] = {",
        *blocks,
        "};",
        "static const Affine projection = " + projection + ";",
        "static const Dense hidden = " + hidden + ";",
        "static const Dense output = " + output + ";",
    ]
    z.close()
    if nwords != 98563 + 768:
        raise ValueError("Wrong count of FP32 coefficients")
    blob = ("\n".join(lines) + "\n").encode("ascii")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.read_bytes() != blob:
        raise FileExistsError("Refusing to overwrite a different file: " + str(out))
    if not out.exists():
        with out.open("xb") as f:
            f.write(blob)
    print(
        f"{nwords} FP32 constants ({nwords * 4} bytes), generated header SHA-256 {hashlib.sha256(blob).hexdigest()}"
    )
    return hashlib.sha256(blob).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    export(a.checkpoint, a.out)
