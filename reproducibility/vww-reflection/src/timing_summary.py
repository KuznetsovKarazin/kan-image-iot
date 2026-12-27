"""Recompute CPU timing statistics from the raw trace."""

import numpy as np


def summarize(raw):
    results = []
    groups = sorted(set((r["model"], r["precision"], r["method"]) for r in raw))
    for model, fmt, method in groups:
        a = [
            r
            for r in raw
            if (r["model"], r["precision"], r["method"]) == (model, fmt, method)
        ]
        t = np.array([int(r["time_ns"]) for r in a]) / 1e6
        results.append(
            dict(
                model=model,
                precision=fmt,
                method=method,
                requests=len(t),
                repeat_pct=100 * np.mean([int(r["repeat"]) for r in a]),
                mean_ms=t.mean(),
                median_ms=np.median(t),
                p95_ms=np.quantile(t, 0.95),
                delta_label_count=sum(int(r["different_from_batch64"]) for r in a),
                delta_gate_count=sum(int(r["gate_difference"]) for r in a),
            )
        )
    return results
