from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def binary_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    """Metrics for labels {0: no fracture, 1: fracture} and scores in [0, 1].

    ``scores`` need not be calibrated probabilities (e.g. max YOLO detection
    confidence); ROC-AUC only depends on their ranking.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    yp = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()

    def div(a, b):
        return float(a / b) if b else float("nan")

    prec = div(tp, tp + fp)
    rec = div(tp, tp + fn)
    out = {
        "threshold": float(threshold),
        "n": int(len(y)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy": div(tp + tn, len(y)),
        "precision": prec,
        "recall": rec,
        "specificity": div(tn, tn + fp),
        "f1": div(2 * prec * rec, prec + rec) if not (np.isnan(prec) or np.isnan(rec)) else float("nan"),
        "roc_auc": float("nan"),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, s))
    return out


def roc_points(y_true, scores):
    fpr, tpr, thr = roc_curve(np.asarray(y_true).astype(int), np.asarray(scores, dtype=float))
    return fpr, tpr, thr


def best_threshold(y_true, scores, metric: str = "f1", grid=None) -> tuple[float, float]:
    """Pick the threshold maximising ``metric`` -- use on VALIDATION data only."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2) if grid is None else grid
    best = (float(grid[0]), -1.0)
    for t in grid:
        v = binary_metrics(y_true, scores, t)[metric]
        if not np.isnan(v) and v > best[1]:
            best = (float(t), float(v))
    return best
