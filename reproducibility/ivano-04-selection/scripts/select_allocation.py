"""Select a per-layer LUT allocation on the IVANO-04 validation set."""

import argparse
import csv
import json
from importlib.util import module_from_spec, spec_from_file_location
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import yaml


SELECTION_DIR = Path(__file__).resolve().parents[1]
PILOT_DIR = SELECTION_DIR.with_name("ivano-04")
validation_spec = spec_from_file_location("ivano04_validation_plan", PILOT_DIR / "scripts/validation_plan.py")
validation_plan = module_from_spec(validation_spec)
validation_spec.loader.exec_module(validation_plan)

DEFAULT_CONFIG = SELECTION_DIR / "configs/selection.yaml"
EXTENDED_SEGMENTS = 11
SAMPLE_BYTES = 1
QUANTIZATION_METADATA_BYTES = 2 * 2
RECONSTRUCTION_BYTES = 3 * 4
KNOT_BYTES = 4


def estimate_lut_bytes(samples):
    return sum(
        in_dim * out_dim * (
            EXTENDED_SEGMENTS * (count * SAMPLE_BYTES + QUANTIZATION_METADATA_BYTES)
            + RECONSTRUCTION_BYTES
        )
        + (EXTENDED_SEGMENTS + 1) * KNOT_BYTES
        for (in_dim, out_dim), count in zip(validation_plan.LUT_LAYER_DIMS, samples, strict=True)
    )


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_name(samples):
    return "lut_" + "_".join(map(str, samples))


def write_candidates(path, costs, budget):
    write_csv(
        path, ("lut_samples_per_segment", "estimated_bytes", "remaining_budget_bytes", "eligible"),
        (
            {
                "lut_samples_per_segment": " ".join(map(str, samples)),
                "estimated_bytes": size,
                "remaining_budget_bytes": budget - size,
                "eligible": size <= budget,
            }
            for samples, size in costs.items()
        ),
    )


def read_selection_plan(path):
    base, entries = validation_plan.read_plan(path)
    base = dict(base)
    choices = base.pop("sample_counts", None)
    if not isinstance(choices, list) or not choices or any(type(value) is not int or value < 2 for value in choices):
        raise ValueError("base.sample_counts must contain integers of at least 2")
    validation_plan.validate_base(base)
    return base, choices, entries


def configured_runs(entries):
    runs = {}
    allocations = set()
    for entry in entries:
        name, allocation = validation_plan.validate_run(entry, runs, ("reference", "ranked"))
        reference = entry.get("reference", False)
        ranked = entry.get("ranked", True)
        if type(reference) is not bool or type(ranked) is not bool:
            raise ValueError(f"{name}: reference and ranked must be boolean")
        if allocation is None:
            if ranked:
                raise ValueError(f"{name}: an FP32 run requires ranked: false")
        else:
            if allocation in allocations:
                raise ValueError(f"{name}: duplicate LUT allocation {allocation}")
            allocations.add(allocation)
        runs[name] = dict(entry, reference=reference, ranked=ranked)

    return runs


def load_candidates(path):
    base, choices, entries = read_selection_plan(path)
    explicit_runs = configured_runs(entries)
    budget = base["lut_budget_bytes"]
    runs = {}
    costs = {}
    for name, run in explicit_runs.items():
        if run["type"] == "lut":
            samples = tuple(run["lut_samples"])
            costs[samples] = estimate_lut_bytes(samples)
            if costs[samples] > budget:
                if run["reference"]:
                    raise ValueError(f"Reference {name} exceeds the LUT budget")
                continue
        runs[name] = run

    for samples in product(sorted(set(choices)), repeat=len(validation_plan.LUT_LAYER_DIMS)):
        if samples in costs:
            continue
        costs[samples] = estimate_lut_bytes(samples)
        if costs[samples] > budget:
            continue
        name = run_name(samples)
        if name in explicit_runs:
            raise ValueError(f"Generated run name conflicts with a configured name: {name}")
        runs[name] = {
            "name": name, "type": "lut", "lut_samples": list(samples), "reference": False, "ranked": True,
        }

    validation_plan.validate_baselines(
        tuple(run["lut_samples"]) if run["type"] == "lut" else None for run in runs.values()
    )
    if not any(run["ranked"] for run in runs.values()):
        raise ValueError("No ranked candidates fit the LUT budget")
    return base, runs, costs


def evaluate(args, base, runs, output_dir):
    plan_path = output_dir / "validation-plan.yaml"
    references = [name for name, run in runs.items() if run["reference"]]
    runs = [{key: value for key, value in run.items() if key not in {"reference", "ranked"}}
            for run in runs.values()]
    plan_path.write_text(yaml.safe_dump({"base": base, "runs": runs}, sort_keys=False), encoding="utf-8")

    evaluation_dir = output_dir / "evaluation"
    subprocess.run(
        [
            sys.executable, str(PILOT_DIR / "scripts/evaluate_validation.py"),
            "--checkpoint", str(args.checkpoint.resolve()), "--lut-kan", str(args.lut_kan.resolve()),
            "--config", str(plan_path), "--output-dir", str(evaluation_dir),
            "--prediction-references", *references,
        ],
        cwd=validation_plan.REPO_ROOT,
        check=True,
    )
    return evaluation_dir


def ranking_key(row):
    return (
        -float(row["person_recall"]), -float(row["person_precision"]), int(row["lut_bytes"]),
        tuple(map(int, row["lut_samples_per_segment"].split())),
    )


def write_selection(output_dir, evaluation_dir, runs, costs, budget):
    with (evaluation_dir / "validation-results.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        diagnostics = [
            field for field in reader.fieldnames
            if field.startswith(("logit_mae_vs_", "changed_predictions_vs_"))
        ]
        fields = [field for field in reader.fieldnames if "_vs_" not in field] + diagnostics
        rows = {row["name"]: {field: row[field] for field in fields} for row in reader}

    for name, run in runs.items():
        if run["type"] == "lut":
            size = int(rows[name]["lut_bytes"])
            if size != costs[tuple(run["lut_samples"])] or int(rows[name]["remaining_budget_bytes"]) != budget - size:
                raise ValueError(f"Unexpected measured LUT footprint for {name}: {size} B")

    comparisons = {
        f"{metric}_delta_vs_{name}_pp": (f"person_{metric}", float(rows[name][f"person_{metric}"]))
        for name, run in runs.items() if run["reference"]
        for metric in ("recall", "precision")
    }
    for row in rows.values():
        for column, (metric, reference_value) in comparisons.items():
            row[column] = (float(row[metric]) - reference_value) * 100

    ranked = sorted((rows[name] for name, run in runs.items() if run["ranked"]), key=ranking_key)
    ranking = [{"rank": rank, **row} for rank, row in enumerate(ranked, 1)]
    unranked = [{"rank": "", **rows[name]} for name, run in runs.items() if not run["ranked"]]
    write_csv(output_dir / "validation-selection.csv", ["rank", *fields, *comparisons], [*ranking, *unranked])

    winner = ranked[0]
    report = json.loads((evaluation_dir / f"{winner['name']}.json").read_text(encoding="utf-8"))
    report = {key: value for key, value in report.items() if "_vs_" not in key or key in diagnostics}
    report.update({column: winner[column] for column in comparisons})
    report["rank"] = 1
    (output_dir / "selected-allocation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selected L={report['lut_samples_per_segment']}, {report['lut_bytes']} B "
          f"({report['remaining_budget_bytes']} B remaining)")


def create_run_directory(root):
    root.mkdir(parents=True, exist_ok=True)
    while True:
        run_dir = root / str(time.time_ns() // 1_000_000)
        try:
            run_dir.mkdir()
        except FileExistsError:
            time.sleep(0.001)
        else:
            return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Local trusted historical checkpoint.")
    parser.add_argument("--lut-kan", type=Path, help="Local checkout of historical LUT-KAN.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Selection YAML.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Parent directory for timestamped runs.")
    parser.add_argument("--dry-run", action="store_true", help="Write candidate costs before inference.")
    args = parser.parse_args()
    if not args.dry_run and (args.checkpoint is None or args.lut_kan is None):
        parser.error("Evaluation requires --checkpoint and --lut-kan")

    try:
        base, runs, costs = load_candidates(args.config)
        validation_plan.validate_input_paths(
            validation_plan.REPO_ROOT / base["validation"], args.checkpoint, args.lut_kan
        )
        output_dir = create_run_directory(args.output_dir.resolve())
    except (OSError, ValueError) as error:
        parser.error(str(error))

    budget = base["lut_budget_bytes"]
    ranked_count = sum(run["ranked"] for run in runs.values())
    print(f"Run directory: {output_dir}", flush=True)
    write_candidates(output_dir / "validation-candidates.csv", costs, budget)
    print(f"{ranked_count} ranked allocations and {len(runs) - ranked_count} unranked runs", flush=True)
    if not args.dry_run:
        evaluation_dir = evaluate(args, base, runs, output_dir)
        write_selection(output_dir, evaluation_dir, runs, costs, budget)


if __name__ == "__main__":
    main()
