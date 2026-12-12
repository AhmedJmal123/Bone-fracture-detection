
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dataset.inspect_dataset import COCO_PATH, INDEX_CSV, ROOT, coco_polygons, load_coco

LABEL_DIR = ROOT / "data" / "processed" / "labels"
VIS_DIR = ROOT / "outputs" / "plots" / "annotation_check"
MIN_AREA_PX = 4.0


def polygon_area(p: np.ndarray) -> float:
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def polygon_to_yolo(poly: np.ndarray, w: int, h: int) -> np.ndarray | None:
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2).copy()
    p[:, 0] = np.clip(p[:, 0], 0, w)
    p[:, 1] = np.clip(p[:, 1], 0, h)
    # drop consecutive duplicate vertices (created e.g. by clipping)
    keep = np.ones(len(p), bool)
    keep[1:] = np.any(np.abs(np.diff(p, axis=0)) > 1e-9, axis=1)
    p = p[keep]
    if len(p) >= 2 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 3 or polygon_area(p) < MIN_AREA_PX:
        return None
    p[:, 0] /= w
    p[:, 1] /= h
    return np.clip(p, 0.0, 1.0)


def yolo_line(norm_poly: np.ndarray, cls: int = 0) -> str:
    return f"{cls} " + " ".join(f"{v:.6f}" for v in norm_poly.reshape(-1))


def parse_yolo_seg(path: Path, w: int, h: int) -> list[np.ndarray]:
    """Read a YOLO-seg label file back to pixel polygons."""
    polys = []
    text = Path(path).read_text().strip()
    for line in text.splitlines():
        vals = line.split()
        if len(vals) < 7:
            continue
        xy = np.asarray(vals[1:], dtype=np.float64).reshape(-1, 2)
        xy[:, 0] *= w
        xy[:, 1] *= h
        polys.append(xy)
    return polys


def convert(index: pd.DataFrame, coco: dict, out_dir: Path = LABEL_DIR) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.txt"):
        old.unlink()
    id2name = {im["id"]: im["file_name"] for im in coco["images"]}
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[id2name[a["image_id"]]].append(a)

    status = []
    for r in index.itertuples():
        stem = Path(r.image_id).stem
        if r.fractured == 0:
            (out_dir / f"{stem}.txt").write_text("")
            status.append(("negative", 0, 0))
            continue
        lines, dropped = [], 0
        for a in anns_by_img.get(r.image_id, []):
            for poly in coco_polygons(a):
                yp = polygon_to_yolo(poly, int(r.width), int(r.height))
                if yp is None:
                    dropped += 1
                else:
                    lines.append(yolo_line(yp))
        if lines:
            (out_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            status.append(("positive", len(lines), dropped))
        else:
            status.append(("excluded_no_valid_polygon", 0, dropped))
    index = index.copy()
    index["label_status"] = [s[0] for s in status]
    index["n_polygons"] = [s[1] for s in status]
    index["n_dropped_polygons"] = [s[2] for s in status]
    return index


def visualize(index: pd.DataFrame, n: int, out_dir: Path = VIS_DIR, seed: int = 0) -> list[Path]:
    from visualization.overlays import GT_COLOR, overlay_mask, polygons_to_mask, side_by_side

    out_dir.mkdir(parents=True, exist_ok=True)
    pos = index[index.label_status == "positive"].sort_values("n_polygons", ascending=False)
    picks = pd.concat([pos.head(2), pos.iloc[2:].sample(min(n - 2, len(pos) - 2), random_state=seed)])
    paths = []
    for r in picks.itertuples():
        img = cv2.imdecode(np.fromfile(str(ROOT / r.path), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        polys = parse_yolo_seg(LABEL_DIR / f"{Path(r.image_id).stem}.txt", w, h)
        mask = polygons_to_mask(polys, h, w)
        over = overlay_mask(img, mask, GT_COLOR)
        for p in polys:  # draw the bounding box derived from the polygon
            x1, y1 = p.min(0)
            x2, y2 = p.max(0)
            cv2.rectangle(over, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), max(2, h // 400))
        out = out_dir / f"{Path(r.image_id).stem}_check.jpg"
        cv2.imwrite(str(out), side_by_side([img, over, mask * 255],
                                           ["Original", f"YOLO-seg labels ({len(polys)})", "Mask"], 400))
        paths.append(out)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--visualize", type=int, default=8)
    args = ap.parse_args(argv)
    if not INDEX_CSV.exists():
        print("index.csv missing - run: python -m dataset.inspect_dataset")
        return 1
    index = pd.read_csv(INDEX_CSV)
    index = convert(index, load_coco(COCO_PATH))
    index.to_csv(INDEX_CSV, index=False)
    counts = index.label_status.value_counts().to_dict()
    summary = {"label_status": {k: int(v) for k, v in counts.items()},
               "n_polygons_written": int(index.n_polygons.sum()),
               "n_polygons_dropped": int(index.n_dropped_polygons.sum())}
    (ROOT / "outputs" / "reports" / "conversion_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if args.visualize:
        for p in visualize(index, args.visualize):
            print("[vis]", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
