from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

PRED_COLOR = (0, 80, 255)    # BGR orange-red
GT_COLOR = (60, 220, 60)     # BGR green


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=PRED_COLOR, alpha: float = 0.45,
                 contour: bool = True) -> np.ndarray:
    out = ensure_bgr(img)
    m = mask > 0
    if m.any():
        layer = out.copy()
        layer[m] = color
        out = cv2.addWeighted(layer, alpha, out, 1 - alpha, 0)
        if contour:
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, color, max(1, out.shape[0] // 400))
    return out


def draw_boxes(img: np.ndarray, boxes: Sequence[Sequence[float]], scores: Sequence[float] | None = None,
               color=PRED_COLOR, label: str = "fracture") -> np.ndarray:
    out = ensure_bgr(img)
    t = max(2, out.shape[0] // 300)
    fs = max(0.5, out.shape[0] / 1000)
    order = range(len(boxes)) if scores is None else sorted(range(len(boxes)), key=lambda i: scores[i])
    for i in order:  # highest confidence drawn last (on top)
        b = boxes[i]
        x1, y1, x2, y2 = map(int, map(round, b[:4]))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, t)
        txt = label if scores is None else f"{label} {scores[i]:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
        y_txt = max(th + 4, y1)
        cv2.rectangle(out, (x1, y_txt - th - 4), (x1 + tw + 4, y_txt), color, -1)
        cv2.putText(out, txt, (x1 + 2, y_txt - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                    max(1, t // 2), cv2.LINE_AA)
    return out


def polygons_to_mask(polys: Sequence[np.ndarray], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        p = np.asarray(p, dtype=np.float32).reshape(-1, 2)
        if len(p) >= 3:
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    return m


def side_by_side(images: Sequence[np.ndarray], titles: Sequence[str] | None = None,
                 height: int = 512) -> np.ndarray:
    tiles = []
    for i, im in enumerate(images):
        im = ensure_bgr(im)
        s = height / im.shape[0]
        im = cv2.resize(im, (max(1, int(im.shape[1] * s)), height))
        if titles:
            cv2.rectangle(im, (0, 0), (im.shape[1], 28), (0, 0, 0), -1)
            cv2.putText(im, titles[i], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
        tiles.append(np.full((height, 6, 3), 255, np.uint8))
    return np.hstack(tiles[:-1])
