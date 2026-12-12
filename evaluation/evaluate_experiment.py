from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.build_variant import VARIANT_ROOT  # noqa: E402
from dataset.convert_annotations import parse_yolo_seg  # noqa: E402
from evaluation.classification_metrics import best_threshold, binary_metrics, roc_points  # noqa: E402
from evaluation.detection_metrics import yolo_val_metrics  # noqa: E402
from evaluation.segmentation_metrics import SegmentationAccumulator  # noqa: E402
from preprocessing.morphology import refine_mask  # noqa: E402
from visualization import charts  # noqa: E402
from visualization.overlays import (GT_COLOR, draw_boxes, overlay_mask, polygons_to_mask,  # noqa: E402
                                    side_by_side)

RESULTS = ROOT / "experiments" / "results"
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.951, 0.05)]
# parameters are in pixels of the cached images (long side 1024)
POSTPROCESS = {
    "none": {},
    "open3": {"open_size": 3},
    "close7": {"close_size": 7},
    "minarea100": {"min_area": 100},
    "close7_minarea100": {"close_size": 7, "min_area": 100},
}
DET_CONF = 0.05


def gt_mask(label_path: Path, h: int, w: int) -> np.ndarray:
    return polygons_to_mask(parse_yolo_seg(label_path, w, h), h, w)


def predict_split(model, img_dir: Path, lbl_dir: Path, imgsz: int, device: str):
    """Returns per-image records and accumulators keyed by (threshold, pp)."""
    paths = sorted(img_dir.glob("*.jpg"))
    accs = {(t, p): SegmentationAccumulator() for t in THRESHOLDS for p in POSTPROCESS}
    records = []
    for i in range(0, len(paths), 16):
        batch = paths[i:i + 16]
        results = model.predict([str(p) for p in batch], imgsz=imgsz, conf=DET_CONF, device=device,
                                retina_masks=True, max_det=30, verbose=False)
        for p, r in zip(batch, results):
            h, w = r.orig_shape
            gt = gt_mask(lbl_dir / f"{p.stem}.txt", h, w)
            label = int(gt.any())
            if r.boxes is not None and len(r.boxes):
                scores = r.boxes.conf.cpu().numpy()
                masks = (r.masks.data.cpu().numpy() > 0.5).astype(np.uint8) if r.masks is not None \
                    else np.zeros((len(scores), h, w), np.uint8)
            else:
                scores, masks = np.zeros(0), np.zeros((0, h, w), np.uint8)
            records.append({"image_id": p.stem, "label": label,
                            "score": float(scores.max()) if len(scores) else 0.0, "n_det": int(len(scores))})
            cache = {}
            for t in THRESHOLDS:
                keep = scores >= t
                key = int(keep.sum())
                if key not in cache:
                    union = masks[keep].max(0) if key else np.zeros((h, w), np.uint8)
                    cache[key] = {pp: (refine_mask(union, **cfg) if cfg and union.any() else union)
                                  for pp, cfg in POSTPROCESS.items()}
                for pp, m in cache[key].items():
                    accs[(t, pp)].update(m, gt)
        print(f"  {min(i + 16, len(paths))}/{len(paths)}", end="\r", flush=True)
    print()
    return pd.DataFrame(records), accs


def save_examples(model, img_dir: Path, lbl_dir: Path, scores: pd.DataFrame, thr: float, pp: dict,
                  imgsz: int, device: str, out_dir: Path, per_kind: int = 3) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    s = scores.copy()
    s["pred"] = (s.score >= thr).astype(int)
    kinds = {"TP": (s.label == 1) & (s.pred == 1), "FN": (s.label == 1) & (s.pred == 0),
             "FP": (s.label == 0) & (s.pred == 1), "TN": (s.label == 0) & (s.pred == 0)}
    saved = []
    for kind, sel in kinds.items():
        sub = s[sel].sort_values("score", ascending=(kind in ("FN", "TN")))
        for r in sub.head(per_kind).itertuples():
            path = img_dir / f"{r.image_id}.jpg"
            img = cv2.imread(str(path))
            h, w = img.shape[:2]
            res = model.predict(str(path), imgsz=imgsz, conf=thr, device=device, retina_masks=True,
                                max_det=30, verbose=False)[0]
            pred = np.zeros((h, w), np.uint8)
            boxes, confs = np.zeros((0, 4)), np.zeros(0)
            if res.boxes is not None and len(res.boxes):
                boxes, confs = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
                if res.masks is not None:
                    pred = (res.masks.data.cpu().numpy() > 0.5).max(0).astype(np.uint8)
                    if pp:
                        pred = refine_mask(pred, **pp)
            gt = gt_mask(lbl_dir / f"{r.image_id}.txt", h, w)
            gt_img = overlay_mask(img, gt, GT_COLOR)
            pr_img = draw_boxes(overlay_mask(img, pred), boxes, confs)
            panel = side_by_side([img, gt_img, pr_img], ["Input (preprocessed)", "Ground truth",
                                                         f"Prediction [{kind}] max={r.score:.2f}"], 420)
            out = out_dir / f"{kind}_{r.image_id}.jpg"
            cv2.imwrite(str(out), panel)
            saved.append(str(out.relative_to(ROOT)).replace("\\", "/"))
    return saved


def evaluate(experiment: str, split: str = "val", device: str | None = None) -> dict:
    import torch
    from ultralytics import YOLO

    run = RESULTS / experiment
    weights = run / "weights" / "best.pt"
    meta_path = Path(str(weights) + ".meta.json")
    meta = json.loads(meta_path.read_text())
    strategy, imgsz = meta["strategy"], meta.get("imgsz", 640)
    device = device or ("0" if torch.cuda.is_available() else "cpu")
    vroot = VARIANT_ROOT / strategy
    eval_dir = run / "eval"
    eval_dir.mkdir(exist_ok=True)
    metrics_path = eval_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics.update({"experiment": experiment, "strategy": strategy, "smoke_test": meta.get("smoke_test", False),
                    "epochs_completed": meta.get("epochs_completed")})

    model = YOLO(str(weights))
    print(f"[eval] {experiment} / {split}: detection metrics")
    det = yolo_val_metrics(model, vroot / "dataset.yaml", split, imgsz, device, eval_dir / f"ultra_{split}")
    print(f"[eval] {experiment} / {split}: per-image predictions")
    scores, accs = predict_split(model, vroot / "images" / split, vroot / "labels" / split, imgsz, device)
    scores.to_csv(eval_dir / f"{split}_scores.csv", index=False)

    if split == "val":
        thr, f1 = best_threshold(scores.label, scores.score, "f1", THRESHOLDS)
        base = accs[(thr, "none")].summary()["dice_mean_pos"]
        best_pp, best_dice = "none", base
        for pp in POSTPROCESS:
            d = accs[(thr, pp)].summary()["dice_mean_pos"]
            if d > best_dice + 1e-3:
                best_pp, best_dice = pp, d
        metrics["selection"] = {"image_threshold": thr, "val_f1_at_threshold": f1, "postprocess": best_pp,
                                "postprocess_params": POSTPROCESS[best_pp], "val_dice_no_pp": base,
                                "val_dice_selected": best_dice}
        meta["image_threshold"] = thr
        meta["postprocess"] = POSTPROCESS[best_pp]
        meta_path.write_text(json.dumps(meta, indent=2))
        metrics["val_threshold_sweep"] = [
            {"threshold": t, **{k: v for k, v in binary_metrics(scores.label, scores.score, t).items()
                                if k in ("precision", "recall", "specificity", "f1")},
             "dice_mean_pos": accs[(t, "none")].summary()["dice_mean_pos"]} for t in THRESHOLDS]
    else:
        if "selection" not in metrics:
            raise RuntimeError("Run the validation evaluation first (threshold must be tuned on val)")
    thr = metrics["selection"]["image_threshold"]
    pp = metrics["selection"]["postprocess"]

    cls = binary_metrics(scores.label, scores.score, thr)
    seg = {name: accs[(thr, name)].summary() for name in POSTPROCESS}
    metrics[split] = {"detection": det, "classification": cls, "segmentation": seg["none"],
                      "segmentation_selected_pp": seg[pp], "segmentation_all_pp": seg}

    charts.confusion_matrix_plot(cls["tp"], cls["fp"], cls["tn"], cls["fn"],
                                 f"{experiment} — {split} (thr {thr:.2f})", eval_dir / f"cm_{split}.png")
    if not np.isnan(cls["roc_auc"]):
        fpr, tpr, _ = roc_points(scores.label, scores.score)
        charts.roc_plot([(experiment, fpr, tpr, cls["roc_auc"])], f"ROC — {split}", eval_dir / f"roc_{split}.png")
    if (run / "results.csv").exists():
        charts.training_curves(run / "results.csv", eval_dir / "training_curves.png")
        charts.validation_metric_curves(run / "results.csv", eval_dir / "val_map_curves.png")
    if split == "test":
        metrics["test"]["examples"] = save_examples(model, vroot / "images" / split, vroot / "labels" / split,
                                                    scores, thr, POSTPROCESS[pp], imgsz, device,
                                                    eval_dir / "examples")
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"split": split, "threshold": thr, "postprocess": pp, "detection": det,
                      "classification": {k: cls[k] for k in ("accuracy", "precision", "recall", "specificity",
                                                             "f1", "roc_auc")},
                      "segmentation": seg["none"], "segmentation_pp": seg[pp]}, indent=2))
    return metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--test", action="store_true", help="final evaluation on the held-out test split")
    ap.add_argument("--device")
    args = ap.parse_args(argv)
    if args.test:
        evaluate(args.experiment, "test", args.device)
    else:
        evaluate(args.experiment, "val", args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
