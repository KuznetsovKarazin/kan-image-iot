import argparse
import csv
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from validation_plan import (
    CLASS_NAMES, LUT_LAYER_DIMS, REPO_ROOT, UNIFORM_SAMPLES, read_plan, validate_base,
    validate_baselines, validate_input_paths, validate_run,
)

sys.path.insert(0, str(REPO_ROOT / "src"))
from models.kan_model import KANImageClassifier
from utils.metrics import calculate_metrics

PERSON_THRESHOLD = 0.37709295749664307
THRESHOLD_DIAGNOSTIC_WINDOW = 0.001
LUT_BUDGET = 479040
LUT_BUILD_CONFIG = {
    "interp": "linear",
    "y_range_method": "minmax",
    "lower_pct": 0.0,
    "upper_pct": 100.0,
    "dtype": "uint8",
    "scheme": "asymmetric",
    "qmin": 0,
    "qmax": 255,
    "meta_dtype": "float16",
    "value_representation": "spline_component",
    "oob_behavior": "zero",
    "boundary_mode": "closed",
}


def load_model(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = saved["model_info"]["config"]
    cnn = config["preprocessor"]
    kan = config["kan"]

    cwd = Path.cwd()
    with TemporaryDirectory() as work:
        try:
            os.chdir(work)
            model = KANImageClassifier(
                input_channels=cnn["input_channels"],
                img_size=config["img_size"],
                num_classes=len(CLASS_NAMES),
                feature_dim=cnn["output_features"],
                kan_hidden_dims=kan["hidden_dims"],
                kan_grid=kan["grid"],
                kan_degree=kan["degree"],
                conv_channels=cnn["conv_channels"],
                use_batch_norm=cnn["use_batch_norm"],
                dropout_rate=cnn["dropout_rate"],
                activation_l1=kan["activation_l1"],
                stochastic_depth_rate=cnn["stochastic_depth_rate"],
                seed=kan["seed"],
            )
        finally:
            os.chdir(cwd)

    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.eval(), saved["epoch"]


def load_validation(path, batch_size):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    validation = datasets.ImageFolder(path, transform=transform)
    expected_classes = {name: index for index, name in enumerate(CLASS_NAMES)}
    if validation.class_to_idx != expected_classes:
        raise ValueError(f"Unexpected validation class mapping: {validation.class_to_idx}")
    return DataLoader(validation, batch_size=batch_size, shuffle=False)


def activate_lut_kan(lut_kan):
    sys.path.insert(0, str(lut_kan.resolve()))


def find_archived_luts(lut_dir):
    lut_files = sorted(path for path in lut_dir.glob("layer*_L16_uint8_asym_fp16.npz") if path.is_file())
    if len(lut_files) != len(LUT_LAYER_DIMS):
        raise ValueError(f"Expected four uniform LUT files under {lut_dir}, found {len(lut_files)}")
    return lut_files


def prepare_lut(model, lut_files, lut_samples, layer_cache):
    from src.kernels.lut_backend_dense_numba import warmup_numba
    from src.kernels.lut_contract import pack_dense_layer
    from src.models.kan_wrapper import PyKANSingleLayerAdapter
    from src.quant.lut_builder import artifact_memory_bytes, build_lut_for_edges
    from src.quant.lut_io import load_lut_npz

    packed_layers = []
    layer_bytes = []
    for layer_idx, ((in_dim, out_dim), samples) in enumerate(zip(LUT_LAYER_DIMS, lut_samples, strict=True)):
        key = (layer_idx, samples)
        if key in layer_cache:
            packed, size = layer_cache[key]
            packed_layers.append(packed)
            layer_bytes.append(size)
            continue
        adapter = PyKANSingleLayerAdapter(model=model.kan.kan, layer_idx=layer_idx, device="cpu")
        edges = adapter.extract_edges()
        if (adapter.in_dim, adapter.out_dim) != (in_dim, out_dim) or len(edges) != in_dim * out_dim:
            raise ValueError(f"Unexpected checkpoint layout for layer {layer_idx}")
        if lut_files is None:
            artifact = build_lut_for_edges(edges, L=samples, **LUT_BUILD_CONFIG)
        else:
            lut_file = lut_files[layer_idx]
            artifact = load_lut_npz(lut_file)
            if artifact.L != samples:
                raise ValueError(f"Expected L={samples} in {lut_file.name}, found {artifact.L}")
        packed = pack_dense_layer(
            artifact, edges=edges, in_dim=in_dim, out_dim=out_dim, boundary_mode="closed"
        )
        warmup_numba(packed, in_dim=in_dim, out_dim=out_dim)
        packed_layers.append(packed)
        size = artifact_memory_bytes(artifact)
        layer_cache[key] = (packed, size)
        layer_bytes.append(size)

    return packed_layers, layer_bytes


def record_prediction_checks(checks, batch_scores, reference_name, labels, start, threshold):
    reference_logits, reference_prob = batch_scores[reference_name]
    checks[reference_name]["near_threshold"] += int(
        np.count_nonzero(np.abs(reference_prob - threshold) <= THRESHOLD_DIAGNOSTIC_WINDOW)
    )
    reference_predictions = reference_prob >= threshold
    for name, (logits, probabilities) in batch_scores.items():
        check = checks[name]
        check["logit_abs_error_sum"] += np.abs(logits - reference_logits).sum(dtype=np.float64)
        predictions = probabilities >= threshold
        for index in np.flatnonzero(predictions != reference_predictions):
            check["changes"].append({
                "image_index": start + int(index) + 1,
                "true_class": CLASS_NAMES[labels[index]],
                "reference_probability": float(reference_prob[index]),
                "variant_probability": float(probabilities[index]),
                "reference_prediction": CLASS_NAMES[int(reference_predictions[index])],
                "variant_prediction": CLASS_NAMES[int(predictions[index])],
            })


def evaluate_heads(model, loader, packed_runs, threshold, fp32_name, reference_names):
    if packed_runs:
        from src.kernels.lut_backend_dense_numba import forward_dense_numba

    labels = []
    predictions = []
    lut_predictions = {name: [] for name in packed_runs}
    checks = {}
    for reference_name in reference_names:
        checks[reference_name] = {
            name: {"logit_abs_error_sum": 0.0, "changes": []}
            for name in (fp32_name, *packed_runs)
        }
        checks[reference_name][reference_name]["near_threshold"] = 0
    processed = 0
    with torch.inference_mode():
        for images, target in loader:
            features = model.preprocessor(images)
            logits = model.kan(features)
            person_probability = torch.softmax(logits, dim=1)[:, 1]
            labels.append(target)
            predictions.append(person_probability >= threshold)
            if checks:
                batch_scores = {fp32_name: (logits.numpy(), person_probability.numpy())}
            if packed_runs:
                lut_input = features.detach().cpu().numpy().astype(np.float32)
                for name, packed_layers in packed_runs.items():
                    lut_logits = lut_input
                    for packed in packed_layers:
                        lut_logits = forward_dense_numba(lut_logits, packed)
                    shifted = lut_logits - lut_logits.max(axis=1, keepdims=True)
                    exp_logits = np.exp(shifted)
                    lut_probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                    person_lut_probability = lut_probabilities[:, 1]
                    lut_predictions[name].append(person_lut_probability >= threshold)
                    if checks:
                        batch_scores[name] = (lut_logits, person_lut_probability)
            for reference_name, reference_checks in checks.items():
                record_prediction_checks(
                    reference_checks, batch_scores, reference_name, target.numpy(), processed, threshold
                )
            if checks:
                processed += len(target)

    y_true = torch.cat(labels).numpy()
    fp32 = calculate_metrics(y_true, torch.cat(predictions).numpy(), CLASS_NAMES)
    lut = {
        name: calculate_metrics(y_true, np.concatenate(values), CLASS_NAMES)
        for name, values in lut_predictions.items()
    }
    return fp32, lut, checks


def load_plan(path):
    base, entries = read_plan(path)
    validate_base(base)
    runs = {}
    for entry in entries:
        name, samples = validate_run(entry, runs)
        runs[name] = samples
    validate_baselines(runs.values())
    return base, runs


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {path}")


def prediction_columns(reference_name):
    return f"logit_mae_vs_{reference_name}", f"changed_predictions_vs_{reference_name}"


def write_table(path, reports, references):
    fields = (
        "name", "variant", "lut_samples_per_segment", "person_recall", "person_precision",
        "lut_bytes", "remaining_budget_bytes", "recall_delta_vs_fp32_pp", "recall_delta_vs_uniform_pp",
        "precision_delta_vs_uniform_pp",
        *(column for label in references.values() for column in prediction_columns(label)),
        "person_f1", "false_positives",
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for name, report in reports.items():
            row = {field: report.get(field) for field in fields}
            row["name"] = name
            (_, false_positives), (false_negatives, true_positives) = report["confusion_matrix"]
            row["false_positives"] = false_positives
            if row["person_f1"] is None:
                total = 2 * true_positives + false_positives + false_negatives
                row["person_f1"] = 2 * true_positives / total if total else 0.0
            if row["lut_samples_per_segment"] is not None:
                row["lut_samples_per_segment"] = " ".join(map(str, row["lut_samples_per_segment"]))
            writer.writerow(row)
    print(f"Table: {path}")


def write_prediction_log(path, reports, checks, references, threshold):
    with path.open("w", encoding="utf-8") as file:
        for index, (reference_name, label) in enumerate(references.items()):
            if index:
                print(file=file)
            mae_column, changed_column = prediction_columns(label)
            reference_checks = checks[reference_name]
            print(f"Reference: {reference_name} | person threshold: {threshold:.17g}", file=file)
            count = reference_checks[reference_name]["near_threshold"]
            samples = reports[reference_name]["samples"]
            print(f"Reference images within {THRESHOLD_DIAGNOSTIC_WINDOW:g} of the threshold: {count} / {samples}", file=file)
            print("Image index is one-based in validation loader order.", file=file)
            for name, report in reports.items():
                print(f"{name} | logit MAE: {report[mae_column]:.9g} | "
                      f"changed predictions: {report[changed_column]} / {report['samples']}", file=file)
                for change in reference_checks[name]["changes"]:
                    print(f"  image {change['image_index']} | true={change['true_class']} | "
                          f"p(person) {change['reference_probability']:.9f} -> {change['variant_probability']:.9f} | "
                          f"{change['reference_prediction']} -> {change['variant_prediction']}", file=file)
    print(f"Prediction checks: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local trusted historical checkpoint.")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lut-kan", type=Path, help="Local checkout of historical LUT-KAN.")
    lut_source = parser.add_mutually_exclusive_group()
    lut_source.add_argument("--lut-dir", type=Path, help="Directory holding the four archived uniform LUTs.")
    lut_source.add_argument("--lut-samples", nargs=4, type=int, help="Build LUTs with these samples per segment.")
    lut_source.add_argument("--config", type=Path, help="YAML validation plan.")
    parser.add_argument("--lut-output", type=Path, help="JSON output for the LUT configuration.")
    parser.add_argument("--output-dir", type=Path, help="Output directory for the YAML validation plan.")
    parser.add_argument("--prediction-references", nargs="*", help="Run names to compare image by image.")
    args = parser.parse_args()
    if args.prediction_references is not None and not args.config:
        parser.error("--prediction-references requires --config")
    threshold, budget = PERSON_THRESHOLD, LUT_BUDGET
    split = "validation"
    if args.config:
        if not args.lut_kan or not args.output_dir:
            parser.error("--config requires --lut-kan and --output-dir")
        if any(value is not None for value in (args.validation, args.output, args.lut_output, args.batch_size)):
            parser.error("--config supplies the validation settings and uses --output-dir for reports")
    else:
        if not args.validation or not args.output or args.output_dir:
            parser.error("Single evaluation requires --validation and --output")
        if args.batch_size is not None and args.batch_size < 1:
            parser.error("--batch-size must be positive")
        lut_args = (args.lut_kan, args.lut_dir or args.lut_samples, args.lut_output)
        if any(lut_args) and not all(lut_args):
            parser.error("LUT evaluation requires --lut-kan, --lut-output and either --lut-dir or --lut-samples")
        if args.lut_samples and min(args.lut_samples) < 2:
            parser.error("--lut-samples values must be at least 2")
        if args.lut_output and args.output.resolve() == args.lut_output.resolve():
            parser.error("--output and --lut-output must identify different files")

    if args.config:
        try:
            base, runs = load_plan(args.config)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        validation = REPO_ROOT / base["validation"]
        batch_size = base["batch_size"]
        threshold = base["person_threshold"]
        budget = base["lut_budget_bytes"]
        split = base.get("split", "validation")
    else:
        validation, batch_size = args.validation, args.batch_size or 32
        runs = {"fp32": None}
        if args.lut_output:
            runs["lut"] = tuple(args.lut_samples) if args.lut_samples else UNIFORM_SAMPLES

    fp32_name = next(name for name, samples in runs.items() if samples is None)
    uniform_name = next((name for name, samples in runs.items() if samples == UNIFORM_SAMPLES), None)
    references = {}
    if args.config:
        if args.prediction_references is None:
            references = {uniform_name: "uniform"}
        else:
            unknown = set(args.prediction_references) - runs.keys()
            if unknown:
                parser.error(f"Unknown prediction references: {', '.join(sorted(unknown))}")
            references = {name: name for name in args.prediction_references}

    try:
        validate_input_paths(validation, args.checkpoint, args.lut_kan)
        lut_files = find_archived_luts(args.lut_dir) if args.lut_dir else None
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.lut_kan:
        activate_lut_kan(args.lut_kan)
    loader = load_validation(validation, batch_size)
    model, epoch = load_model(args.checkpoint)
    packed_runs, layer_sizes, layer_cache = {}, {}, {}
    for name, samples in runs.items():
        if samples is not None:
            packed_runs[name], layer_sizes[name] = prepare_lut(model, lut_files, samples, layer_cache)
            print(f"Prepared {name}, L={list(samples)}: {sum(layer_sizes[name])} B", flush=True)
    print(f"Evaluating FP32 and {len(packed_runs)} LUT configuration(s) on {len(loader.dataset)} {split} images",
          flush=True)
    metrics, lut_metrics, checks = evaluate_heads(model, loader, packed_runs, threshold, fp32_name, references)
    uniform_recall = float(lut_metrics[uniform_name]["recall"]) if uniform_name is not None else None
    report = {
        "variant": "fp32",
        "split": split,
        "checkpoint_epoch": epoch,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "person_threshold": threshold,
        "samples": len(loader.dataset),
        "class_to_idx": loader.dataset.class_to_idx,
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
        "person_recall": float(metrics["recall"]),
        "person_precision": float(metrics["precision"]),
        "person_f1": float(metrics["f1"]),
        "lut_bytes": None,
        "remaining_budget_bytes": None,
        "recall_delta_vs_fp32_pp": 0.0,
        "recall_delta_vs_uniform_pp": (
            (float(metrics["recall"]) - uniform_recall) * 100 if uniform_recall is not None else None
        ),
        "batch_size": batch_size,
        "device": "cpu",
        "versions": {
            package: version(package) for package in ("torch", "torchvision", "pykan", "Pillow", "scikit-learn")
        },
    }
    reports = {}
    for name, samples in runs.items():
        if samples is None:
            reports[name] = report
            continue
        result = lut_metrics[name]
        recall = float(result["recall"])
        sizes = layer_sizes[name]
        lut_report = dict(
            report,
            variant="lut_uniform" if len(set(samples)) == 1 else "lut_per_layer",
            lut_samples_per_segment=samples,
            lut_layer_bytes=sizes,
            lut_bytes=sum(sizes),
            remaining_budget_bytes=budget - sum(sizes),
            confusion_matrix=result["confusion_matrix"].tolist(),
            person_recall=recall,
            person_precision=float(result["precision"]),
            person_f1=float(result["f1"]),
            recall_delta_vs_fp32_pp=(recall - report["person_recall"]) * 100,
            recall_delta_vs_uniform_pp=(recall - uniform_recall) * 100 if uniform_recall is not None else None,
            versions={**report["versions"], "numpy": version("numpy"), "numba": version("numba")},
        )
        if args.lut_dir is None:
            lut_report["lut_source"] = "generated_from_checkpoint"
            lut_report["lut_build_config"] = LUT_BUILD_CONFIG
        reports[name] = lut_report

    if args.config:
        uniform_precision = reports[uniform_name]["person_precision"]
        for name, result in reports.items():
            result["precision_delta_vs_uniform_pp"] = (result["person_precision"] - uniform_precision) * 100
            for reference_name, label in references.items():
                mae_column, changed_column = prediction_columns(label)
                check = checks[reference_name][name]
                result[mae_column] = float(check["logit_abs_error_sum"] / (result["samples"] * len(CLASS_NAMES)))
                result[changed_column] = len(check["changes"])


    for name, result in reports.items():
        print(f"{name}: person recall {result['person_recall']:.2%} | precision {result['person_precision']:.2%}")
        if args.config:
            path = args.output_dir / f"{name}.json"
        else:
            path = args.output if name == "fp32" else args.lut_output
        write_report(path, result)
    if args.config:
        write_table(args.output_dir / f"{split}-results.csv", reports, references)
        if references:
            write_prediction_log(args.output_dir / "prediction-checks.log", reports, checks, references, threshold)


if __name__ == "__main__":
    main()
