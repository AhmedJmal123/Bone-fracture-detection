from __future__ import annotations

from pathlib import Path


def yolo_val_metrics(model, data_yaml: str | Path, split: str, imgsz: int, device: str,
                     save_dir: Path | None = None) -> dict:
    """Box & mask Precision, Recall, mAP@50, mAP@50:95 on one split.

    Uses the Ultralytics validator (conf=0.001, IoU-NMS 0.7, COCO-style 101-point AP).
    """
    kw = dict(data=str(data_yaml), split=split, imgsz=imgsz, device=device, batch=8, plots=True,
              verbose=False, workers=0)
    if save_dir is not None:
        kw.update(project=str(save_dir.parent), name=save_dir.name, exist_ok=True)
    r = model.val(**kw)
    out = {}
    for prefix, m in (("box", r.box), ("mask", r.seg)):
        out[f"{prefix}_precision"] = float(m.mp)
        out[f"{prefix}_recall"] = float(m.mr)
        out[f"{prefix}_map50"] = float(m.map50)
        out[f"{prefix}_map50_95"] = float(m.map)
    return out
