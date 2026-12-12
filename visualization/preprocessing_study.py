
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.convert_annotations import LABEL_DIR, parse_yolo_seg  # noqa: E402
from preprocessing.image_preprocessing import (STRATEGIES, apply_clahe, apply_strategy,  # noqa: E402
                                               read_image, scaled_kernel)
from preprocessing.morphology import OPERATION_INFO, OPERATIONS, apply_operation, to_gray  # noqa: E402
from visualization.overlays import polygons_to_mask, side_by_side  # noqa: E402

OUT = ROOT / "outputs" / "plots" / "preprocessing"


def _contour(img, mask, color=(60, 220, 60)):
    out = img.copy()
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, max(1, img.shape[0] // 300))
    return out


def _crop_around(img, mask, pad=0.25):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    y1, y2, x1, x2 = ys.min(), ys.max(), xs.min(), xs.max()
    s = int(max(y2 - y1, x2 - x1) * (0.5 + pad)) + 20
    cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
    return img[max(0, cy - s):min(h, cy + s), max(0, cx - s):min(w, cx + s)]


def gallery(index: pd.DataFrame, ids: list[str]) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for image_id in ids:
        r = index.loc[image_id]
        img = read_image(ROOT / r.path)
        h, w = img.shape[:2]
        mask = polygons_to_mask(parse_yolo_seg(LABEL_DIR / f"{Path(image_id).stem}.txt", w, h), h, w)
        tiles, names = [], []
        for name in STRATEGIES:
            proc = apply_strategy(img, name)
            tiles.append(_crop_around(_contour(proc, mask), mask))
            names.append(name)
        rows = [side_by_side(tiles[i:i + 4], names[i:i + 4], 300) for i in range(0, len(tiles), 4)]
        wmax = max(r_.shape[1] for r_ in rows)
        rows = [cv2.copyMakeBorder(r_, 0, 6, 0, wmax - r_.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                for r_ in rows]
        p = OUT / f"strategies_{Path(image_id).stem}.jpg"
        cv2.imwrite(str(p), np.vstack(rows))
        paths.append(p)
    return paths


def operator_gallery(index: pd.DataFrame, image_id: str) -> Path:
    r = index.loc[image_id]
    g = apply_clahe(to_gray(read_image(ROOT / r.path)))
    rows = []
    for k640 in (3, 11, 25):
        k = scaled_kernel(k640, g.shape)
        tiles, names = [g], [f"CLAHE input (k={k640}@640 -> {k}px)"]
        for op in OPERATIONS:
            out = apply_operation(g, op, k, "ellipse")
            if op in ("tophat", "blackhat", "gradient"):
                out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
            tiles.append(out)
            names.append(OPERATION_INFO[op]["name"])
        rows.append(side_by_side(tiles, names, 260))
    p = OUT / f"operators_{Path(image_id).stem}.jpg"
    cv2.imwrite(str(p), np.vstack(rows))
    return p


def cnr_study(index: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    res = {name: [] for name in STRATEGIES}
    for image_id in ids:
        r = index.loc[image_id]
        img = read_image(ROOT / r.path)
        h, w = img.shape[:2]
        mask = polygons_to_mask(parse_yolo_seg(LABEL_DIR / f"{Path(image_id).stem}.txt", w, h), h, w)
        if mask.sum() < 20:
            continue
        k = scaled_kernel(15, (h, w))
        ring = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) - mask
        if ring.sum() < 20:
            continue
        for name in STRATEGIES:
            g = cv2.cvtColor(apply_strategy(img, name), cv2.COLOR_BGR2GRAY).astype(np.float32)
            inside, around = g[mask > 0], g[ring > 0]
            res[name].append(abs(inside.mean() - around.mean()) / (around.std() + 1e-6))
    rows = [{"strategy": n, "cnr_mean": float(np.mean(v)), "cnr_median": float(np.median(v)), "n_images": len(v)}
            for n, v in res.items()]
    return pd.DataFrame(rows).sort_values("cnr_mean", ascending=False)


def main() -> int:
    index = pd.read_csv(ROOT / "data" / "processed" / "index.csv").set_index("image_id")
    train = (ROOT / "data" / "splits" / "train.txt").read_text().split()
    pos = [i for i in train if index.loc[i, "fractured"] == 1]
    rng = np.random.default_rng(0)
    big = [i for i in pos if index.loc[i, "width"] > 1000]
    small = [i for i in pos if index.loc[i, "width"] < 1000]
    picks = list(rng.choice(small, 2, replace=False)) + list(rng.choice(big, 1, replace=False))
    for p in gallery(index, picks):
        print("[gallery]", p.relative_to(ROOT))
    print("[operators]", operator_gallery(index, picks[-1]).relative_to(ROOT))
    df = cnr_study(index, pos)
    df.to_csv(ROOT / "outputs" / "reports" / "preprocessing_cnr.csv", index=False)
    from visualization.charts import metric_bars
    metric_bars(df.rename(columns={"strategy": "experiment"}), ["cnr_mean", "cnr_median"],
                path=OUT / "cnr_by_strategy.png", title_prefix="fracture ")
    print(df.to_string(index=False))
    (ROOT / "outputs" / "reports" / "preprocessing_study.json").write_text(json.dumps(
        {"gallery_images": picks, "cnr_split": "train", "n_images": int(df.n_images.max())}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
