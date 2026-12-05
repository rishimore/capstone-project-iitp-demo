"""Business-cost helpers for the cancellation-risk models (Part B Stages 2-3, Part E)."""
import numpy as np

COST_FN = 120.0   # INR: a cancellation that was not flagged (wasted rider dispatch)
COST_FP = 15.0    # INR: a flag on an order that would have completed (proactive confirmation call)
THRESHOLDS = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 2)


def confusion(y, p, t):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tn, fp, fn, tp


def cost_per_1000(y, p, t):
    tn, fp, fn, tp = confusion(y, p, t)
    return (COST_FN * fn + COST_FP * fp) / len(np.asarray(y)) * 1000


def sweep(y, p, thresholds=THRESHOLDS):
    """Expected cost (INR per 1,000 orders) for each threshold; returns (best_threshold, list of rows)."""
    rows = []
    for t in thresholds:
        tn, fp, fn, tp = confusion(y, p, t)
        rows.append({"threshold": float(t), "fn": fn, "fp": fp, "tp": tp,
                     "cost_per_1000": (COST_FN * fn + COST_FP * fp) / len(np.asarray(y)) * 1000})
    best = min(rows, key=lambda r: (r["cost_per_1000"], r["threshold"]))
    return best["threshold"], rows
