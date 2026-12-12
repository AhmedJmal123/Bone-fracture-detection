
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from dataset.inspect_dataset import INDEX_CSV, ROOT

SPLIT_DIR = ROOT / "data" / "splits"
SPLITS = ("train", "val", "test")


def make_split(index: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed: int = 42) -> dict[str, list[str]]:
    df = index[index.label_status.isin(["positive", "negative"])].copy()
    # unit = duplicate group (or the image itself)
    df["unit"] = np.where(df.dup_group >= 0, "dup" + df.dup_group.astype(str), df.image_id)
    units = df.groupby("unit").agg(fractured=("fractured", "max"), region=("region", "first"),
                                   images=("image_id", list)).reset_index()
    units["stratum"] = units.fractured.astype(str) + "_" + units.region
    rng = np.random.default_rng(seed)
    out = {s: [] for s in SPLITS}
    for _, g in units.groupby("stratum", sort=True):
        idx = rng.permutation(len(g))
        n = len(g)
        n_val = int(round(n * ratios[1]))
        n_test = int(round(n * ratios[2]))
        n_train = n - n_val - n_test
        parts = {"train": idx[:n_train], "val": idx[n_train:n_train + n_val], "test": idx[n_train + n_val:]}
        for s, ii in parts.items():
            for imgs in g.iloc[ii].images:
                out[s].extend(imgs)
    return {s: sorted(v) for s, v in out.items()}


def check_leakage(index: pd.DataFrame, splits: dict[str, list[str]]) -> dict:
    md5 = index.set_index("image_id").md5
    seen_ids, seen_md5 = {}, {}
    id_overlap, md5_overlap = [], []
    for s, ids in splits.items():
        for i in ids:
            if i in seen_ids:
                id_overlap.append(i)
            seen_ids[i] = s
            h = md5[i]
            if h in seen_md5 and seen_md5[h] != s:
                md5_overlap.append(i)
            seen_md5.setdefault(h, s)
    return {"image_id_overlap": id_overlap, "duplicate_content_across_splits": md5_overlap}


def load_splits() -> dict[str, list[str]]:
    return {s: (SPLIT_DIR / f"{s}.txt").read_text().split() for s in SPLITS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    index = pd.read_csv(INDEX_CSV)
    if "label_status" not in index:
        print("Run dataset.convert_annotations first")
        return 1
    splits = make_split(index, seed=args.seed)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for s, ids in splits.items():
        (SPLIT_DIR / f"{s}.txt").write_text("\n".join(ids) + "\n")
    leak = check_leakage(index, splits)
    by_id = index.set_index("image_id")
    summary = {"seed": args.seed, "leakage": leak}
    for s, ids in splits.items():
        sub = by_id.loc[ids]
        summary[s] = {"n_images": len(ids), "n_fractured": int(sub.fractured.sum()),
                      "fracture_ratio": round(float(sub.fractured.mean()), 4),
                      "n_instances": int(sub.n_polygons.sum()),
                      "regions": {k: int(v) for k, v in sub.region.value_counts().items()}}
    (SPLIT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if leak["image_id_overlap"] or leak["duplicate_content_across_splits"]:
        print("LEAKAGE DETECTED")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
