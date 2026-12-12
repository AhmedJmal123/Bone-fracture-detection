from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np

from .morphology import enhance, to_gray


def read_image(path: str | Path) -> np.ndarray:

    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def decode_bytes(buf: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Uploaded file is not a decodable image")
    return img


def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def normalize(img: np.ndarray) -> np.ndarray:
    g = to_gray(img)
    return cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    g = to_gray(img)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return clahe.apply(g)


def letterbox(img: np.ndarray, size: int = 640, color: int = 114):

    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    shape = (size, size) + resized.shape[2:]
    out = np.full(shape, color, dtype=resized.dtype)
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out, scale, (pad_x, pad_y)


REF_SIZE = 640  # kernel sizes are expressed for an image whose long side is 640 px (YOLO input)


def scaled_kernel(kernel_size: int, shape_hw: tuple[int, int], ref_size: int = REF_SIZE) -> int:
    k = round(kernel_size * max(shape_hw) / ref_size)
    k = max(3, k)
    return k if k % 2 else k + 1


@dataclass
class Strategy:
    name: str
    clahe: bool = False
    morph: str | None = None          # one of morphology.OPERATIONS
    kernel_size: int = 11             # at REF_SIZE; scaled to the native resolution
    kernel_shape: str = "ellipse"
    iterations: int = 1
    weight: float = 1.0
    clip_limit: float = 2.0
    tile_grid: int = 8
    description: str = ""
    # optional extra enhancement steps applied after ``morph``:
    # [{"op": "blackhat", "kernel_size": 11, "weight": 1.0}, ...]  (each computed on the CLAHE image)
    steps: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Strategy":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})



STRATEGIES: dict[str, Strategy] = {
    "original": Strategy("original", description="Raw image (grayscale), no enhancement."),
    "clahe": Strategy("clahe", clahe=True, description="CLAHE (clip 2.0, 8x8 tiles)."),
    "clahe_opening": Strategy("clahe_opening", clahe=True, morph="opening", kernel_size=5,
                              description="CLAHE then grayscale opening (ellipse, 5 px @640)."),
    "clahe_closing": Strategy("clahe_closing", clahe=True, morph="closing", kernel_size=5,
                              description="CLAHE then grayscale closing (ellipse, 5 px @640)."),
    "clahe_tophat": Strategy("clahe_tophat", clahe=True, morph="tophat", kernel_size=11,
                             description="CLAHE + white top-hat: I + WTH(I) (ellipse, 11 px @640)."),
    "clahe_blackhat": Strategy("clahe_blackhat", clahe=True, morph="blackhat", kernel_size=11,
                               description="CLAHE − black-hat: I − BTH(I) (ellipse, 11 px @640)."),
    "clahe_gradient": Strategy("clahe_gradient", clahe=True, morph="gradient", kernel_size=3, weight=0.5,
                               description="CLAHE + 0.5 × morphological gradient (ellipse, 3 px @640)."),
}


CUSTOM_STRATEGY_DIR = Path(__file__).resolve().parents[1] / "experiments" / "configs"


def get_strategy(name: str) -> Strategy:
    if name in STRATEGIES:
        return STRATEGIES[name]
    custom = CUSTOM_STRATEGY_DIR / f"strategy_{name}.json"
    if custom.exists():
        s = Strategy.from_dict(json.loads(custom.read_text(encoding="utf-8")))
        STRATEGIES[name] = s
        return s
    raise KeyError(f"Unknown strategy '{name}'. Available: {list(STRATEGIES)}")


def save_custom_strategy(s: Strategy) -> Path:
    CUSTOM_STRATEGY_DIR.mkdir(parents=True, exist_ok=True)
    p = CUSTOM_STRATEGY_DIR / f"strategy_{s.name}.json"
    p.write_text(json.dumps(s.to_dict(), indent=2), encoding="utf-8")
    STRATEGIES[s.name] = s
    return p


def apply_strategy(img: np.ndarray, strategy: str | Strategy | dict) -> np.ndarray:
    if isinstance(strategy, dict):
        s = Strategy.from_dict(strategy)
    elif isinstance(strategy, str):
        s = get_strategy(strategy)
    else:
        s = strategy
    g = to_gray(img)
    if s.clahe:
        g = apply_clahe(g, s.clip_limit, s.tile_grid)
    base = g
    if s.morph:
        k = scaled_kernel(s.kernel_size, base.shape[:2])
        g = enhance(base, s.morph, k, s.kernel_shape, s.iterations, s.weight)
    for st in s.steps:
        # additive / subtractive residues computed on the (CLAHE) base, accumulated on g
        k = scaled_kernel(int(st.get("kernel_size", 11)), base.shape[:2])
        delta = enhance(base, st["op"], k, st.get("kernel_shape", s.kernel_shape), 1,
                        float(st.get("weight", 1.0))).astype(np.int16) - base.astype(np.int16)
        g = np.clip(g.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
