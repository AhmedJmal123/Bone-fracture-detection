from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.convert_annotations import LABEL_DIR, parse_yolo_seg  # noqa: E402
from dataset.inspect_dataset import INDEX_CSV  # noqa: E402
from preprocessing.image_preprocessing import apply_clahe, apply_strategy, get_strategy, read_image, scaled_kernel  # noqa: E402
from preprocessing.morphology import OPERATION_INFO, OPERATIONS, apply_operation, to_gray  # noqa: E402
from visualization.overlays import polygons_to_mask, side_by_side  # noqa: E402

EXPERIMENTS = {
    "exp1": "original", "exp2": "clahe", "exp3": "clahe_opening", "exp4": "clahe_closing",
    "exp5": "clahe_tophat", "exp6": "clahe_blackhat", "exp7": "clahe_gradient", "exp8": "clahe_combo",
}
OUT_DIR = ROOT / "outputs" / "demo"


def find_image(name: str, index: pd.DataFrame) -> tuple[str, Path]:
    p = Path(name)
    if p.exists():
        return p.stem, p
    stem = p.stem if p.suffix else name
    row = index[index.image_id == f"{stem}.jpg"]
    if row.empty:
        raise SystemExit(f"Image '{name}' introuvable. Exemple d'identifiant valide : IMG0002395")
    return stem, ROOT / row.iloc[0].path


def which_split(stem: str) -> str:
    for s in ("train", "val", "test"):
        f = ROOT / "data" / "splits" / f"{s}.txt"
        if f.exists() and f"{stem}.jpg" in f.read_text().split():
            return s
    try:
        from dataset.split_dataset import load_splits
        for s, ids in load_splits().items():
            if f"{stem}.jpg" in set(ids):
                return s
    except Exception:
        pass
    return "?"


def draw_contour(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (60, 220, 60), max(2, max(img.shape[:2]) // 300))
    return out


def crop_box(mask: np.ndarray, pad: float = 0.6) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    s = max(x1 - x0, y1 - y0)
    p = int(s * pad) + 20
    h, w = mask.shape
    return max(0, x0 - p), max(0, y0 - p), min(w, x1 + p), min(h, y1 + p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", help="identifiant (IMG0002395) ou chemin d'un fichier image")
    g.add_argument("--random-fractured", action="store_true", help="une image fracturée tirée au hasard")
    ap.add_argument("--exp", nargs="+", default=[], help="exp1..exp8, noms de stratégie, ou 'all'")
    ap.add_argument("--op", nargs="+", default=[], choices=OPERATIONS, help="opérateur(s) morphologique(s), sortie brute")
    ap.add_argument("--kernel", type=int, default=11, help="taille du noyau pour --op (px, à 640 px de côté)")
    ap.add_argument("--shape", default="ellipse", choices=["rect", "ellipse", "cross"])
    ap.add_argument("--iterations", type=int, default=1)
    ap.add_argument("--clahe", action="store_true", help="appliquer le CLAHE avant --op")
    ap.add_argument("--contour", action="store_true", help="dessiner en vert le contour annoté par le médecin")
    ap.add_argument("--zoom", action="store_true", help="recadrer autour de la fracture")
    ap.add_argument("--height", type=int, default=600, help="hauteur de chaque vignette (px)")
    ap.add_argument("--no-open", action="store_true", help="ne pas ouvrir l'image produite")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # accents lisibles dans la console Windows
    except Exception:
        pass

    index = pd.read_csv(INDEX_CSV)
    if args.random_fractured:
        row = index[index.fractured == 1].sample(1).iloc[0]
        stem, path = Path(row.image_id).stem, ROOT / row.path
    else:
        stem, path = find_image(args.image, index)
    exps = list(EXPERIMENTS) if args.exp == ["all"] else args.exp
    if not exps and not args.op:
        exps = ["exp1", "exp2", "exp6"]

    img = read_image(path)  # rotation EXIF appliquée, comme à l'entraînement
    h, w = img.shape[:2]
    mask = None
    lbl = LABEL_DIR / f"{stem}.txt"
    if lbl.exists():
        mask = polygons_to_mask(parse_yolo_seg(lbl, w, h), h, w)

    panels, titles = [to_gray(img)], ["Original"]
    for e in exps:
        strat = EXPERIMENTS.get(e, e)
        get_strategy(strat)  # erreur claire si le nom est inconnu
        panels.append(apply_strategy(img, strat))
        titles.append(f"{e} ({strat})" if e in EXPERIMENTS else strat)
    base = apply_clahe(to_gray(img)) if args.clahe else to_gray(img)
    k = scaled_kernel(args.kernel, (h, w))
    for op in args.op:
        out = apply_operation(base, op, k, args.shape, args.iterations)
        if op in ("tophat", "blackhat"):  # sorties très sombres : étirées pour être visibles
            out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
        panels.append(out)
        titles.append(f"{'CLAHE + ' if args.clahe else ''}{OPERATION_INFO[op]['name']} k={args.kernel}")

    if args.contour and mask is not None and mask.any():
        panels = [draw_contour(p, mask) for p in panels]
    if args.zoom and mask is not None:
        box = crop_box(mask)
        if box:
            x0, y0, x1, y1 = box
            panels = [p[y0:y1, x0:x1] for p in panels]

    sheet = side_by_side(panels, titles, height=args.height)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_".join(exps + args.op) or "original"
    out_path = OUT_DIR / f"{stem}_{tag}{'_zoom' if args.zoom else ''}.png"
    cv2.imencode(".png", sheet)[1].tofile(str(out_path))

    n_frac = 0 if mask is None else len(parse_yolo_seg(lbl, w, h))
    print(f"Image     : {stem} ({w}x{h}px), split = {which_split(stem)}, fractures annotées = {n_frac}")
    print(f"Résultat  : {out_path}")
    if not args.no_open and hasattr(os, "startfile"):
        os.startfile(out_path)  # ouvre la visionneuse d'images Windows
    return 0


if __name__ == "__main__":
    sys.exit(main())
