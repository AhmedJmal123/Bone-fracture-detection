from __future__ import annotations

import numpy as np


def dice(pred: np.ndarray, gt: np.ndarray, empty_value: float = 1.0) -> float:
    p, g = pred > 0, gt > 0
    s = p.sum() + g.sum()
    if s == 0:
        return empty_value
    return float(2.0 * np.logical_and(p, g).sum() / s)


def iou(pred: np.ndarray, gt: np.ndarray, empty_value: float = 1.0) -> float:
    p, g = pred > 0, gt > 0
    u = np.logical_or(p, g).sum()
    if u == 0:
        return empty_value
    return float(np.logical_and(p, g).sum() / u)


class SegmentationAccumulator:

    def __init__(self) -> None:
        self.tp = self.fp = self.fn = 0
        self.dice_pos: list[float] = []
        self.iou_pos: list[float] = []

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        p, g = pred > 0, gt > 0
        tp = int(np.logical_and(p, g).sum())
        self.tp += tp
        self.fp += int(p.sum()) - tp
        self.fn += int(g.sum()) - tp
        if g.any():
            self.dice_pos.append(dice(p, g))
            self.iou_pos.append(iou(p, g))

    def summary(self) -> dict[str, float]:
        tp, fp, fn = self.tp, self.fp, self.fn
        return {
            "dice_mean_pos": float(np.mean(self.dice_pos)) if self.dice_pos else float("nan"),
            "iou_mean_pos": float(np.mean(self.iou_pos)) if self.iou_pos else float("nan"),
            "dice_micro": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else float("nan"),
            "iou_micro": tp / (tp + fp + fn) if (tp + fp + fn) else float("nan"),
            "n_pos_images": len(self.dice_pos),
        }
