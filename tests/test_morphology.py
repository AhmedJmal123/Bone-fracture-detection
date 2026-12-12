import cv2
import numpy as np
import pytest

from preprocessing import morphology as M
from preprocessing.image_preprocessing import (STRATEGIES, apply_clahe, apply_strategy,
                                               letterbox, normalize)


@pytest.fixture
def bone():
    """Synthetic 'bone': bright bar with a thin dark 'fracture' gap and a bright speck."""
    img = np.full((100, 120), 40, np.uint8)
    img[30:70, 10:110] = 200          # bone
    img[30:70, 60:62] = 60            # 2-px dark fracture line
    img[10, 10] = 255                 # isolated bright noise pixel
    return img


def test_kernel_shapes_and_odd_size():
    for shape in M.KERNEL_SHAPES:
        k = M.get_kernel(4, shape)
        assert k.shape == (5, 5)
    with pytest.raises(ValueError):
        M.get_kernel(3, "hexagon")


def test_input_not_modified(bone):
    ref = bone.copy()
    for op in M.OPERATIONS:
        M.apply_operation(bone, op, 5, "rect", 1)
    assert np.array_equal(ref, bone)


def test_erosion_dilation_ordering(bone):
    e = M.apply_operation(bone, "erosion", 3, "rect")
    d = M.apply_operation(bone, "dilation", 3, "rect")
    assert (e <= bone).all() and (d >= bone).all()


def test_opening_removes_bright_speck(bone):
    o = M.apply_operation(bone, "opening", 3, "rect")
    assert o[10, 10] == 40


def test_closing_fills_thin_dark_gap(bone):
    c = M.apply_operation(bone, "closing", 5, "rect")
    assert c[50, 60] == 200  # the fracture gap disappears -> closing can hide fractures


def test_blackhat_highlights_fracture(bone):
    b = M.apply_operation(bone, "blackhat", 5, "rect")
    assert b[50, 60] == 140 and b[50, 30] == 0


def test_tophat_matches_definition(bone):
    k = M.get_kernel(5, "rect")
    expected = cv2.subtract(bone, cv2.morphologyEx(bone, cv2.MORPH_OPEN, k))
    assert np.array_equal(M.apply_operation(bone, "tophat", 5, "rect"), expected)


def test_gradient_is_dilation_minus_erosion(bone):
    g = M.apply_operation(bone, "gradient", 3, "rect")
    d = M.apply_operation(bone, "dilation", 3, "rect").astype(int)
    e = M.apply_operation(bone, "erosion", 3, "rect").astype(int)
    assert np.array_equal(g.astype(int), d - e)


def test_iterations_increase_effect(bone):
    e1 = M.apply_operation(bone, "erosion", 3, "rect", 1)
    e3 = M.apply_operation(bone, "erosion", 3, "rect", 3)
    assert e3.sum() < e1.sum()


def test_pipeline_and_apply_all(bone):
    p = M.apply_pipeline(bone, [{"op": "opening", "kernel_size": 3}, M.MorphStep("closing", 3)])
    assert p.shape == bone.shape
    res = M.apply_all(bone)
    assert set(res) == set(M.OPERATIONS)


def test_color_input_converted():
    img = np.random.randint(0, 255, (50, 60, 3), np.uint8)
    out = M.apply_operation(img, "opening")
    assert out.shape == (50, 60) and out.dtype == np.uint8


def test_enhance_blackhat_darkens_fracture(bone):
    out = M.enhance(bone, "blackhat", 5, "rect")
    assert out[50, 60] < bone[50, 60] or out[50, 60] == 0
    assert out[50, 30] == bone[50, 30]


def test_refine_mask_small_components():
    m = np.zeros((50, 50), np.uint8)
    m[5:25, 5:25] = 1
    m[40, 40] = 1
    r = M.refine_mask(m, min_area=10)
    assert r[40, 40] == 0 and r[10, 10] == 1
    assert len(M.mask_contours(r)) == 1


def test_strategies_preserve_geometry(bone):
    for name in STRATEGIES:
        out = apply_strategy(bone, name)
        assert out.shape == bone.shape + (3,) and out.dtype == np.uint8


def test_custom_strategy_roundtrip(bone, tmp_path, monkeypatch):
    import preprocessing.image_preprocessing as ip
    monkeypatch.setattr(ip, "CUSTOM_STRATEGY_DIR", tmp_path)
    s = ip.Strategy("tmp_combo", clahe=True, morph="blackhat", steps=[{"op": "gradient", "kernel_size": 3,
                                                                      "weight": 0.5}])
    ip.save_custom_strategy(s)
    ip.STRATEGIES.pop("tmp_combo")
    assert ip.get_strategy("tmp_combo").steps == s.steps   # reloaded from disk
    out = ip.apply_strategy(bone, "tmp_combo")
    assert out.shape == bone.shape + (3,)
    assert not np.array_equal(out[..., 0], ip.apply_strategy(bone, "clahe_blackhat")[..., 0])
    ip.STRATEGIES.pop("tmp_combo")


def test_clahe_normalize_letterbox(bone):
    assert apply_clahe(bone).shape == bone.shape
    n = normalize(bone)
    assert n.min() == 0 and n.max() == 255
    lb, s, (px, py) = letterbox(bone, 64)
    assert lb.shape == (64, 64)
    assert abs(s - 64 / 120) < 1e-9 and px == 0 and py > 0
