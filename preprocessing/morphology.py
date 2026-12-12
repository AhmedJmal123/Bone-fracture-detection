from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np

KERNEL_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}

_CV_OPS = {
    "erosion": None,
    "dilation": None,
    "opening": cv2.MORPH_OPEN,
    "closing": cv2.MORPH_CLOSE,
    "tophat": cv2.MORPH_TOPHAT,
    "blackhat": cv2.MORPH_BLACKHAT,
    "gradient": cv2.MORPH_GRADIENT,
}

OPERATIONS: tuple[str, ...] = tuple(_CV_OPS.keys())

OPERATION_INFO: dict[str, dict[str, str]] = {
    "erosion": {
        "name": "Erosion",
        "formula": "(f ⊖ B)(x) = min_{b∈B} f(x+b)",
        "purpose": "Shrinks bright regions and enlarges dark ones.",
        "fracture_effect": "Can widen a dark fracture gap, but also thins cortical bone and erases fine detail.",
    },
    "dilation": {
        "name": "Dilation",
        "formula": "(f ⊕ B)(x) = max_{b∈B} f(x-b)",
        "purpose": "Grows bright regions and fills small dark gaps.",
        "fracture_effect": "Risky: thin dark fracture lines narrower than the kernel can disappear.",
    },
    "opening": {
        "name": "Opening",
        "formula": "f ∘ B = (f ⊖ B) ⊕ B",
        "purpose": "Removes small bright noise while preserving larger structures.",
        "fracture_effect": "Smooths noise; fracture lines (dark) are mostly preserved, fine bright texture is lost.",
    },
    "closing": {
        "name": "Closing",
        "formula": "f • B = (f ⊕ B) ⊖ B",
        "purpose": "Fills small dark holes and gaps.",
        "fracture_effect": "Risky: hairline fractures (dark gaps) can be filled in and become less visible.",
    },
    "tophat": {
        "name": "White Top-Hat",
        "formula": "WTH(f) = f − (f ∘ B)",
        "purpose": "Extracts small bright structures relative to the local background.",
        "fracture_effect": "Highlights cortical edges and bright fragment borders; corrects uneven illumination.",
    },
    "blackhat": {
        "name": "Black-Hat",
        "formula": "BTH(f) = (f • B) − f",
        "purpose": "Extracts small dark structures on a bright background.",
        "fracture_effect": "Directly targets dark fracture lines crossing bright bone, but also joint spaces and noise.",
    },
    "gradient": {
        "name": "Morphological Gradient",
        "formula": "∇(f) = (f ⊕ B) − (f ⊖ B)",
        "purpose": "Edge strength map.",
        "fracture_effect": "Outlines bone contours and cortical breaks / step-offs.",
    },
}


def to_gray(img: np.ndarray) -> np.ndarray:
    """Return a uint8 single-channel copy of ``img``."""
    if img is None:
        raise ValueError("Image is None")
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = img[..., 0]
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img.copy()


def get_kernel(size: int = 5, shape: str = "ellipse") -> np.ndarray:
    if shape not in KERNEL_SHAPES:
        raise ValueError(f"Unknown kernel shape '{shape}'. Choose from {list(KERNEL_SHAPES)}")
    size = int(size)
    if size < 1:
        raise ValueError("Kernel size must be >= 1")
    if size % 2 == 0:
        size += 1  # odd sizes keep the anchor centred
    return cv2.getStructuringElement(KERNEL_SHAPES[shape], (size, size))


def apply_operation(img: np.ndarray, op: str, kernel_size: int = 5,
                    kernel_shape: str = "ellipse", iterations: int = 1) -> np.ndarray:
    """Apply a single morphological operation to a (converted) grayscale image."""
    if op not in _CV_OPS:
        raise ValueError(f"Unknown operation '{op}'. Choose from {OPERATIONS}")
    gray = to_gray(img)
    k = get_kernel(kernel_size, kernel_shape)
    it = max(1, int(iterations))
    if op == "erosion":
        return cv2.erode(gray, k, iterations=it)
    if op == "dilation":
        return cv2.dilate(gray, k, iterations=it)
    return cv2.morphologyEx(gray, _CV_OPS[op], k, iterations=it)


@dataclass
class MorphStep:
    op: str
    kernel_size: int = 5
    kernel_shape: str = "ellipse"
    iterations: int = 1


def apply_pipeline(img: np.ndarray, steps: Sequence[MorphStep | dict]) -> np.ndarray:
    """Apply a sequence of operations (each step consumes the previous output)."""
    out = to_gray(img)
    for s in steps:
        if isinstance(s, dict):
            s = MorphStep(**s)
        out = apply_operation(out, s.op, s.kernel_size, s.kernel_shape, s.iterations)
    return out


def apply_all(img: np.ndarray, ops: Iterable[str] = OPERATIONS, kernel_size: int = 5,
              kernel_shape: str = "ellipse", iterations: int = 1) -> dict[str, np.ndarray]:
    """Apply several operations independently to the same input."""
    gray = to_gray(img)
    return {op: apply_operation(gray, op, kernel_size, kernel_shape, iterations) for op in ops}


def enhance(img: np.ndarray, op: str, kernel_size: int = 15, kernel_shape: str = "ellipse",
            iterations: int = 1, weight: float = 1.0) -> np.ndarray:
    """Use a morphology operation as an *enhancement* of the input image.

    - opening / closing / erosion / dilation : the filtered image replaces the input.
    - tophat   : I + w·WTH(I)   (boost small bright details)
    - blackhat : I − w·BTH(I)   (darken small dark details, e.g. fracture lines)
    - gradient : I + w·∇(I)     (boost edges)

    Results are saturated to [0, 255]. Anatomy is preserved, unlike the raw
    top-hat / black-hat / gradient outputs which are mostly black images.
    """
    gray = to_gray(img)
    res = apply_operation(gray, op, kernel_size, kernel_shape, iterations)
    if op in ("opening", "closing", "erosion", "dilation"):
        return res
    g = gray.astype(np.float32)
    r = res.astype(np.float32) * float(weight)
    if op == "blackhat":
        out = g - r
    else:
        out = g + r
    return np.clip(out, 0, 255).astype(np.uint8)


def refine_mask(mask: np.ndarray, open_size: int = 0, close_size: int = 0,
                min_area: int = 0, kernel_shape: str = "ellipse") -> np.ndarray:
    """Binary mask post-processing: opening, closing and small-component removal."""
    m = (mask > 0).astype(np.uint8)
    if open_size and open_size > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, get_kernel(open_size, kernel_shape))
    if close_size and close_size > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, get_kernel(close_size, kernel_shape))
    if min_area and min_area > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        m = keep[lab].astype(np.uint8)
    return m


def refine_mask_scaled(mask: np.ndarray, ref_size: int = 1024, **params) -> np.ndarray:
    """``refine_mask`` with parameters expressed for an image whose long side is ``ref_size`` px.

    Post-processing parameters are tuned on cached images (long side 1024);
    this makes them resolution-independent at inference time.
    """
    if not params or not any(params.get(k) for k in ("open_size", "close_size", "min_area")):
        return (mask > 0).astype(np.uint8)
    h, w = mask.shape[:2]
    s = ref_size / max(h, w)
    if abs(s - 1) < 1e-3:
        return refine_mask(mask, **params)
    small = cv2.resize((mask > 0).astype(np.uint8), (max(1, round(w * s)), max(1, round(h * s))),
                       interpolation=cv2.INTER_NEAREST)
    small = refine_mask(small, **params)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def mask_contours(mask: np.ndarray) -> list[np.ndarray]:
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)
