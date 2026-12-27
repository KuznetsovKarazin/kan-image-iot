"""Verify the stored transfer study without network, torch or the image archives."""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    for args in [
        ("../verify.py", "--hash-only"),
        ("external/audit.py",),
        ("retrospective/recount.py", "--check"),
        ("analysis.py", "--check"),
        ("external/check_predictions.py",),
        ("resolution.py", "--check"),
        ("consistency/recount.py", "--check"),
        ("consistency/scalar_check.py",),
        ("latency.py",),
    ]:
        subprocess.run(
            [sys.executable, HERE / args[0], *args[1:]],
            cwd=HERE.parent,
            check=True,
            env=env,
        )
    print(
        "PASS. Transfer tables and checksums agree. No weights or pixels were loaded."
    )
