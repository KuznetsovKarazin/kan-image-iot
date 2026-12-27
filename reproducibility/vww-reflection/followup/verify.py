"""Reproduce the follow-up tables from saved predictions, with no network or torch."""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, BASE / script, *args], cwd=BASE.parent, check=True)


def check_schedules():
    with (BASE / "results/training_replay.csv").open(newline="") as src:
        replay = {row["model"]: row for row in csv.DictReader(src)}
    if len(replay) != 6:
        raise ValueError("Missing or duplicate fits")
    for seed in range(42, 45):
        plans = []
        for kind, size in (("KAN", 91232), ("MLP", 98563)):
            model = f"{kind}_{seed}"
            data = json.loads((BASE / f"checkpoints/{model}.json").read_text())
            if (data["kind"], data["parameters"], data["seed"]) != (kind, size, seed):
                raise ValueError(model)
            row = replay[model]
            if (
                int(row["train_n"]),
                int(row["val_N"]),
                float(row["val_max_delta"]),
                int(row["val_flips"]),
            ) != (2048, 256, 0.0, 0):
                raise ValueError(f"{model} replay diagnostics")
            trace = data["trace"]
            if [r["epoch"] for r in trace] != list(range(1, 17)):
                raise ValueError(f"{model} epoch sequence")
            plans.append(
                (data["initial_body"], [(r["lr"], r["schedule"]) for r in trace])
            )
        if plans[0] != plans[1]:
            raise ValueError(f"Unmatched training schedule at seed {seed}")
    print("Paired initialization and 16 epoch schedules agree for all three seeds.")


def main():
    run("../verify.py", "--hash-only")
    check_schedules()
    with tempfile.TemporaryDirectory() as work:
        out = Path(work) / "tables"
        out.mkdir()
        run("paired/report.py", BASE / "scores", out)
        files = {f.name for f in (BASE / "results").glob("*.csv")} - {
            "training_replay.csv"
        }
        if len(files) != 6 or {f.name for f in out.glob("*.csv")} != files:
            raise ValueError("Unexpected table set")
        for name in sorted(files):
            if (out / name).read_bytes() != (BASE / "results" / name).read_bytes():
                raise ValueError(f"Recount differs for {name}")
    run("paired/audit.py")
    run("ptq/recount.py", "--check")
    run("ptq/recount_scalar.py")
    print(
        "PASS. To recompute training_replay.csv from pixels, use paired/check_fit.py."
    )


if __name__ == "__main__":
    main()
