from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from preprocessing.image_preprocessing import apply_strategy, read_image, to_bgr
from preprocessing.morphology import refine_mask_scaled
from visualization.overlays import draw_boxes, overlay_mask, side_by_side

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "weights" / "fracture_yolo_seg.pt"


def load_meta(weights: Path) -> dict:
    meta_path = Path(str(weights) + ".meta.json")
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


@dataclass
class Prediction:
    boxes: np.ndarray                     # (N, 4) xyxy, original image pixels
    scores: np.ndarray                    # (N,)
    masks: np.ndarray                     # (N, H, W) uint8 {0,1}
    union_mask: np.ndarray                # (H, W) uint8 {0,1}
    image_score: float                    # max detection confidence (0 if none) -- NOT a calibrated probability
    has_fracture: bool
    threshold: float
    strategy: str
    processed: np.ndarray                 # preprocessed image fed to the model (BGR)
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "Fracture" if self.has_fracture else "No Fracture"


class FracturePredictor:
    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, device: str | None = None,
                 imgsz: int | None = None, strategy: str | None = None):
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"Model weights not found: {weights}. Train a model first (see README: 'Training').")
        from ultralytics import YOLO  # imported lazily: heavy import

        self.weights = weights
        self.meta = load_meta(weights)
        self.model = YOLO(str(weights))
        self.strategy = strategy or self.meta.get("strategy", "original")
        spec = self.meta.get("strategy_spec")
        if strategy is None and spec:
            from preprocessing.image_preprocessing import STRATEGIES, Strategy
            STRATEGIES.setdefault(spec["name"], Strategy.from_dict(spec))
        self.imgsz = int(imgsz or self.meta.get("imgsz", 640))
        self.threshold = float(self.meta.get("image_threshold", 0.25))
        self.postprocess = self.meta.get("postprocess") or {}
        if device is None:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        self.device = device

    def predict(self, img: np.ndarray, threshold: float | None = None, det_conf: float = 0.05,
                postprocess: dict | None = None, apply_preprocessing: bool = True,
                strategy: str | None = None) -> Prediction:
        """Run the model on a raw image (any channel count, original geometry).

        ``det_conf`` is the low confidence floor for raw detections; ``threshold``
        is the image-level decision threshold (default: value tuned on validation).
        """
        thr = self.threshold if threshold is None else float(threshold)
        pp = self.postprocess if postprocess is None else postprocess
        strategy = strategy or self.strategy
        proc = apply_strategy(img, strategy) if apply_preprocessing else to_bgr(img)
        h, w = proc.shape[:2]
        # max_det bounds memory: retina masks are full-resolution (H x W) per detection
        res = self.model.predict(proc, imgsz=self.imgsz, conf=det_conf, device=self.device,
                                 retina_masks=True, max_det=30, verbose=False)[0]
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
        else:
            boxes, scores = np.zeros((0, 4)), np.zeros((0,))
        if res.masks is not None and len(res.boxes):
            masks = (res.masks.data.cpu().numpy() > 0.5).astype(np.uint8)
            if masks.shape[1:] != (h, w):
                masks = np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in masks])
        else:
            masks = np.zeros((0, h, w), np.uint8)

        keep = scores >= thr
        kept_masks = masks[keep]
        union = kept_masks.max(axis=0) if len(kept_masks) else np.zeros((h, w), np.uint8)
        if pp and union.any():
            union = refine_mask_scaled(union, **pp)
        image_score = float(scores.max()) if len(scores) else 0.0
        return Prediction(boxes=boxes[keep], scores=scores[keep], masks=kept_masks, union_mask=union,
                          image_score=image_score, has_fracture=bool(keep.any()), threshold=thr,
                          strategy=strategy, processed=proc, meta=self.meta)


def render(img: np.ndarray, pred: Prediction) -> np.ndarray:
    """Annotated copy of the ORIGINAL image (mask + boxes + verdict banner)."""
    out = overlay_mask(to_bgr(img), pred.union_mask)
    out = draw_boxes(out, pred.boxes, pred.scores)
    txt = f"{pred.label}  (max conf {pred.image_score:.2f}, thr {pred.threshold:.2f})"
    color = (0, 0, 200) if pred.has_fracture else (0, 140, 0)
    fs = max(0.6, out.shape[1] / 1200)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 16), color, -1)
    cv2.putText(out, txt, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fracture detection on X-ray images")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "predictions")
    args = ap.parse_args(argv)
    predictor = FracturePredictor(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    for p in args.images:
        img = read_image(p)
        pred = predictor.predict(img, threshold=args.threshold)
        ann = render(img, pred)
        cv2.imwrite(str(args.out / f"{p.stem}_pred.jpg"), side_by_side([img, ann], ["Original", "Prediction"]))
        print(f"{p.name}: {pred.label} | max conf={pred.image_score:.3f} | "
              f"{len(pred.boxes)} region(s) | mask px={int(pred.union_mask.sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
