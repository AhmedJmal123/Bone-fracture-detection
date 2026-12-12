from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#52514e"]
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "semibold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "font.size": 10, "lines.linewidth": 2,
    "legend.frameon": False,
})


def _save(fig, path: str | Path | None):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def training_curves(results_csv: str | Path, path=None):
    """Train vs validation losses (one small multiple per loss) from Ultralytics results.csv."""
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    losses = [c.split("/")[1] for c in df.columns if c.startswith("train/") and c.endswith("_loss")]
    fig, axes = plt.subplots(1, len(losses), figsize=(3.6 * len(losses), 3.2), squeeze=False)
    for ax, loss in zip(axes[0], losses):
        ax.plot(df["epoch"], df[f"train/{loss}"], color=SERIES[0], label="train")
        if f"val/{loss}" in df:
            ax.plot(df["epoch"], df[f"val/{loss}"], color=SERIES[1], label="validation")
        ax.set_title(loss.replace("_", " "))
        ax.set_xlabel("epoch")
    axes[0][0].legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, path)


def validation_metric_curves(results_csv: str | Path, path=None):
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    cols = [("metrics/mAP50(B)", "box mAP50"), ("metrics/mAP50(M)", "mask mAP50"),
            ("metrics/mAP50-95(M)", "mask mAP50-95")]
    cols = [c for c in cols if c[0] in df]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, (c, lab) in enumerate(cols):
        ax.plot(df["epoch"], df[c], color=SERIES[i], label=lab)
    ax.set_title("Validation mAP per epoch")
    ax.set_xlabel("epoch")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def confusion_matrix_plot(tp: int, fp: int, tn: int, fn: int, title="Confusion matrix", path=None):
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.grid(False)
    ax.imshow(cm, cmap="Blues", vmin=0)
    labels = ["No fracture", "Fracture"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    thr = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > thr else TEXT)
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def roc_plot(curves: Sequence[tuple[str, np.ndarray, np.ndarray, float]], title="ROC curve", path=None):
    """curves: list of (label, fpr, tpr, auc)."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.2, linestyle="--")
    for i, (lab, fpr, tpr, auc) in enumerate(curves):
        ax.plot(fpr, tpr, color=SERIES[i % len(SERIES)], label=f"{lab} (AUC {auc:.3f})")
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def metric_bars(df: pd.DataFrame, metrics: Sequence[str], label_col: str = "experiment",
                path=None, title_prefix: str = ""):
    """Small multiples: one horizontal bar chart per metric, experiments on the y axis."""
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 0.42 * len(df) + 1.4), sharey=True, squeeze=False)
    names = df[label_col].tolist()
    y = np.arange(len(names))
    for ax, m in zip(axes[0], metrics):
        vals = df[m].astype(float).to_numpy()
        best = np.nanargmax(vals) if np.isfinite(vals).any() else -1
        colors = [SERIES[0] if i == best else "#9ec3ef" for i in range(len(vals))]
        ax.barh(y, np.nan_to_num(vals), color=colors, height=0.68, edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, vals):
            if np.isfinite(v):
                ax.text(v, yi, f" {v:.3f}", va="center", fontsize=8, color=TEXT_2)
        ax.set_title(f"{title_prefix}{m}", fontsize=10)
        ax.set_xlim(0, max(1e-6, np.nanmax(vals)) * 1.28 if np.isfinite(vals).any() else 1)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    axes[0][0].set_yticks(y, names)
    fig.tight_layout()
    return _save(fig, path)
