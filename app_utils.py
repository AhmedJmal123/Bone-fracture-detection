from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "experiments" / "results"
WEIGHTS = ROOT / "models" / "weights" / "fracture_yolo_seg.pt"
ALLOWED_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]

DISCLAIMER = ("⚠️ **Educational / research prototype — not a medical device.** "
              "Predictions must never be used for diagnosis or treatment decisions.")

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.verdict {border-radius: 10px; padding: 14px 18px; margin: 6px 0 12px 0; font-size: 1.15rem;
          font-weight: 600; border: 1px solid rgba(128,128,128,.25);}
.verdict.pos {background: rgba(235,104,52,.14); border-left: 6px solid #eb6834;}
.verdict.neg {background: rgba(27,175,122,.14); border-left: 6px solid #1baf7a;}
.small-muted {opacity: .75; font-size: .9rem;}
</style>
"""


def setup_page(title: str, icon: str = "🦴") -> None:
    """Inject shared CSS. Page config / titles are set once by the navigation in app.py."""
    st.markdown(CSS, unsafe_allow_html=True)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def load_uploaded(file) -> np.ndarray | None:
    from preprocessing.image_preprocessing import decode_bytes
    try:
        return decode_bytes(file.getvalue())
    except ValueError:
        st.error("This file could not be decoded as an image. Please upload a PNG/JPEG/BMP/TIFF X-ray.")
        return None


def load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(weights: str, mtime: float):
    from models.inference import FracturePredictor
    return FracturePredictor(weights)
