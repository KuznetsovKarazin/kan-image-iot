import re
from pathlib import Path


PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parents[1]
LUT_LAYER_DIMS = ((64, 24), (24, 16), (16, 8), (8, 2))
UNIFORM_SAMPLES = (16,) * len(LUT_LAYER_DIMS)
CLASS_NAMES = ("no_person", "person")
BASE_FIELDS = {"validation", "batch_size", "person_threshold", "lut_budget_bytes"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}


def read_plan(path):
    import yaml

    try:
        plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(plan, dict) or set(plan) != {"base", "runs"}:
        raise ValueError("Expected a validation plan with base and runs")
    if not isinstance(plan["base"], dict):
        raise ValueError("base must be a mapping")
    if not isinstance(plan["runs"], list):
        raise ValueError("runs must be a list")
    return plan["base"], plan["runs"]


def validate_base(base):
    if set(base) - {"split"} != BASE_FIELDS:
        raise ValueError(f"base must contain {', '.join(sorted(BASE_FIELDS))}")
    if base.get("split", "validation") not in ("validation", "test"):
        raise ValueError("base.split must be validation or test")
    if not isinstance(base["validation"], str) or not base["validation"].strip():
        raise ValueError("base.validation must be a non-empty path")
    for key in ("batch_size", "lut_budget_bytes"):
        if type(base[key]) is not int or base[key] < 1:
            raise ValueError(f"base.{key} must be a positive integer")
    threshold = base["person_threshold"]
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("base.person_threshold must be between 0 and 1")


def validate_run(entry, names, extra_fields=()):
    if not isinstance(entry, dict):
        raise ValueError("Each run must be a mapping")
    name, kind = entry.get("name"), entry.get("type")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in names:
        raise ValueError(f"Invalid or duplicate run name: {name!r}")
    allowed_fields = {"name", "type", *extra_fields}
    if kind == "fp32" and not entry.keys() - allowed_fields:
        return name, None
    if kind == "lut" and not entry.keys() - (allowed_fields | {"lut_samples"}):
        samples = entry.get("lut_samples")
        if not isinstance(samples, list) or len(samples) != len(LUT_LAYER_DIMS) or any(
            type(value) is not int or value < 2 for value in samples
        ):
            raise ValueError(f"{name}: lut_samples requires {len(LUT_LAYER_DIMS)} integers of at least 2")
        return name, tuple(samples)
    raise ValueError(f"{name}: expected an FP32 run or a LUT run with lut_samples and supported fields")


def validate_baselines(allocations):
    allocations = tuple(allocations)
    if allocations.count(None) != 1 or allocations.count(UNIFORM_SAMPLES) != 1:
        raise ValueError("The plan must contain one FP32 run and one eligible uniform L=16 LUT")


def validate_input_paths(validation, checkpoint=None, lut_kan=None):
    if checkpoint is not None and not checkpoint.is_file():
        raise ValueError(f"Checkpoint file not found: {checkpoint}")
    if lut_kan is not None and not (lut_kan / "src/quant/lut_io.py").is_file():
        raise ValueError(f"LUT-KAN source not found under {lut_kan}")
    if not validation.is_dir():
        raise ValueError(f"Validation directory not found: {validation}")
    classes = {path.name for path in validation.iterdir() if path.is_dir()}
    if classes != set(CLASS_NAMES):
        raise ValueError(f"Validation directory must contain no_person and person class directories: {validation}")
    for name in CLASS_NAMES:
        class_dir = validation / name
        if not any(path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file() for path in class_dir.rglob("*")):
            raise ValueError(f"No supported validation images under {class_dir}")
