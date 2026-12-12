from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from dataset.convert_annotations import LABEL_DIR
from dataset.inspect_dataset import INDEX_CSV, ROOT
from dataset.split_dataset import SPLITS, load_splits
from preprocessing.image_preprocessing import apply_strategy, get_strategy, read_image

VARIANT_ROOT = ROOT / "data" / "processed" / "variants"


def _process(src: Path, dst: Path, strategy: str, cache_size: int) -> None:
    img = read_image(src)
    out = apply_strategy(img, strategy)
    h, w = out.shape[:2]
    s = cache_size / max(h, w)
    if s < 1:
        out = cv2.resize(out, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"encode failed: {src}")
    buf.tofile(str(dst))


def build_variant(strategy: str, cache_size: int = 1024, force: bool = False, workers: int = 8) -> Path:
    get_strategy(strategy)  # raises KeyError if unknown; also loads custom strategies (experiments/configs)
    root = VARIANT_ROOT / strategy
    yaml_path = root / "dataset.yaml"
    if yaml_path.exists() and not force:
        print(f"[variant] {strategy} already built")
        return yaml_path
    if root.exists():
        shutil.rmtree(root)
    index = pd.read_csv(INDEX_CSV).set_index("image_id")
    splits = load_splits()
    jobs = []
    for s in SPLITS:
        (root / "images" / s).mkdir(parents=True, exist_ok=True)
        (root / "labels" / s).mkdir(parents=True, exist_ok=True)
        for image_id in splits[s]:
            stem = Path(image_id).stem
            shutil.copyfile(LABEL_DIR / f"{stem}.txt", root / "labels" / s / f"{stem}.txt")
            jobs.append((ROOT / index.loc[image_id, "path"], root / "images" / s / f"{stem}.jpg"))
    print(f"[variant] {strategy}: processing {len(jobs)} images")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _process(j[0], j[1], strategy, cache_size), jobs))
    cfg = {"path": str(root.resolve()).replace("\\", "/"), "train": "images/train", "val": "images/val",
           "test": "images/test", "names": {0: "fracture"}}
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return yaml_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True, nargs="+")
    ap.add_argument("--cache-size", type=int, default=1024)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    for s in args.strategy:
        print(build_variant(s, args.cache_size, args.force))
    return 0


if __name__ == "__main__":
    sys.exit(main())
