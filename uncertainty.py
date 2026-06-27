"""Rerank both methods inside paired, month-stratified bootstrap samples."""

import argparse
from pathlib import Path

import numpy as np

from core import PRIMARY, ROOT, SEED, rank, write_json


def hits(order, weights, y, k):
    """Fraud in first k slots of ranked rows, counting sampled multiplicities."""
    if k == 0:
        return 0
    # Only materialise the leading prefix needed to fill the budget.
    end = min(len(order), k * 2 + 32)
    while True:
        ids = order[:end]
        counts = weights[ids]
        c = np.cumsum(counts)
        if c[-1] >= k:
            i = int(np.searchsorted(c, k))
            return int(counts[: i + 1] @ y[ids[: i + 1]] - (c[i] - k) * y[ids[i]])
        if end == len(order):
            raise ValueError("Insufficient sampled rows")
        end = min(len(order), end * 2)


def main(out, repeats=500):
    with np.load(out / "evaluation.npz") as rows:
        strata = []
        for m in (6, 7):
            ix = rows["month"] == m
            y = rows["fraud_bool"][ix].astype(np.int64)
            order = [
                rank(rows[key][ix], rows["tie"][ix]) for key in ("logistic", "lightgbm")
            ]
            strata.append((y, order, int(len(y) * PRIMARY)))
    rng = np.random.default_rng(SEED + 1)
    sample = []
    for _ in range(repeats):
        pos = baseline = challenger = 0
        for y, orders, k in strata:
            w = np.bincount(rng.integers(0, len(y), size=len(y)), minlength=len(y))
            pos += int(w @ y)
            baseline += hits(orders[0], w, y, k)
            challenger += hits(orders[1], w, y, k)
        sample.append([challenger - baseline, 100 * (challenger - baseline) / pos])
    ci = np.percentile(sample, [2.5, 97.5], axis=0)
    result = dict(
        months=[6, 7],
        repeats=repeats,
        seed=SEED + 1,
        delta_count_95ci=ci[:, 0].tolist(),
        delta_recall_pp_95ci=ci[:, 1].tolist(),
    )
    write_json(out / "bootstrap.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    main(parser.parse_args().out)
