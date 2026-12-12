from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from visualization import charts  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
PLOTS = ROOT / "outputs" / "plots"
DEPLOY = ROOT / "models" / "weights" / "fracture_yolo_seg.pt"
PRIMARY = "val_mask_map50"
TIEBREAK = "val_roc_auc"
MORPH_STRATEGIES = ["clahe_opening", "clahe_closing", "clahe_tophat", "clahe_blackhat", "clahe_gradient"]


def _flatten(prefix: str, block: dict) -> dict:
    out = {}
    det, cls = block.get("detection", {}), block.get("classification", {})
    seg, segp = block.get("segmentation", {}), block.get("segmentation_selected_pp", {})
    for k in ("box_precision", "box_recall", "box_map50", "box_map50_95",
              "mask_precision", "mask_recall", "mask_map50", "mask_map50_95"):
        out[f"{prefix}_{k}"] = det.get(k)
    for k in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc"):
        out[f"{prefix}_{k}"] = cls.get(k)
    out[f"{prefix}_dice"] = seg.get("dice_mean_pos")
    out[f"{prefix}_iou"] = seg.get("iou_mean_pos")
    out[f"{prefix}_dice_pp"] = segp.get("dice_mean_pos")
    out[f"{prefix}_iou_pp"] = segp.get("iou_mean_pos")
    return out


def collect() -> pd.DataFrame:
    rows = []
    for mp in sorted(RESULTS.glob("exp*/eval/metrics.json")):
        m = json.loads(mp.read_text())
        if "val" not in m:
            continue
        r = {"experiment": m["experiment"], "strategy": m["strategy"], "epochs": m.get("epochs_completed"),
             "smoke_test": m.get("smoke_test"), "threshold": m["selection"]["image_threshold"],
             "postprocess": m["selection"]["postprocess"]}
        r.update(_flatten("val", m["val"]))
        if "test" in m:
            r.update(_flatten("test", m["test"]))
        rows.append(r)
    return pd.DataFrame(rows)


def select_best(df: pd.DataFrame) -> pd.Series:
    d = df[~df.smoke_test.fillna(False).astype(bool)] if (~df.smoke_test.fillna(False).astype(bool)).any() else df
    return d.sort_values([PRIMARY, TIEBREAK], ascending=False).iloc[0]


def make_exp8(df: pd.DataFrame) -> dict:
    """Combine the two best CLAHE+morphology enhancements (validation ranking)."""
    from preprocessing.image_preprocessing import Strategy, get_strategy, save_custom_strategy
    morph = df[df.strategy.isin(MORPH_STRATEGIES)].sort_values([PRIMARY, TIEBREAK], ascending=False)
    if len(morph) < 2:
        raise RuntimeError("Need at least two finished CLAHE+morphology experiments")
    a, b = get_strategy(morph.iloc[0].strategy), get_strategy(morph.iloc[1].strategy)
    s = Strategy(name="clahe_combo", clahe=True, morph=a.morph, kernel_size=a.kernel_size, weight=a.weight,
                 steps=[{"op": b.morph, "kernel_size": b.kernel_size, "weight": b.weight}],
                 description=f"CLAHE + {a.morph} + {b.morph} (two best morphology enhancements on validation)")
    path = save_custom_strategy(s)
    info = {"strategy": s.to_dict(), "derived_from": [morph.iloc[0].experiment, morph.iloc[1].experiment],
            "criterion": PRIMARY}
    (ROOT / "experiments" / "configs" / "exp8_selection.json").write_text(json.dumps(info, indent=2))
    print(f"[exp8] {s.description} -> {path}")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy", action="store_true")
    ap.add_argument("--make-exp8", action="store_true")
    args = ap.parse_args(argv)
    df = collect()
    if df.empty:
        print("No evaluated experiments found.")
        return 1
    df.to_csv(RESULTS / "comparison.csv", index=False)
    print(df[["experiment", "strategy", "epochs", "val_box_map50", "val_mask_map50", "val_mask_map50_95",
              "val_f1", "val_roc_auc", "val_dice"]].to_string(index=False))

    charts.metric_bars(df, ["val_box_map50", "val_mask_map50", "val_mask_map50_95"], path=PLOTS /
                       "comparison_val_detection.png")
    charts.metric_bars(df, ["val_f1", "val_roc_auc", "val_dice"], path=PLOTS / "comparison_val_cls_seg.png")
    if "test_mask_map50" in df and df.test_mask_map50.notna().any():
        t = df[df.test_mask_map50.notna()]
        charts.metric_bars(t, ["test_box_map50", "test_mask_map50", "test_mask_map50_95"],
                           path=PLOTS / "comparison_test_detection.png")
        charts.metric_bars(t, ["test_f1", "test_roc_auc", "test_dice"], path=PLOTS / "comparison_test_cls_seg.png")

    best = select_best(df)
    sel = {"selected_experiment": best.experiment, "strategy": best.strategy, "criterion": PRIMARY,
           "tiebreak": TIEBREAK, PRIMARY: float(best[PRIMARY]), TIEBREAK: float(best[TIEBREAK])}
    (RESULTS / "selection.json").write_text(json.dumps(sel, indent=2))
    print("[select]", json.dumps(sel))

    if args.make_exp8:
        make_exp8(df)
    if args.deploy:
        src = RESULTS / best.experiment / "weights" / "best.pt"
        DEPLOY.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, DEPLOY)
        shutil.copyfile(str(src) + ".meta.json", str(DEPLOY) + ".meta.json")
        print(f"[deploy] {src} -> {DEPLOY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
