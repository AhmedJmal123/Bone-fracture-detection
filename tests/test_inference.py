from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.classification_metrics import best_threshold, binary_metrics
from evaluation.segmentation_metrics import SegmentationAccumulator, dice, iou
from models.inference import DEFAULT_WEIGHTS, FracturePredictor, render
from preprocessing.image_preprocessing import read_image
from preprocessing.morphology import refine_mask_scaled

ROOT = Path(__file__).resolve().parents[1]
HAS_MODEL = DEFAULT_WEIGHTS.exists()


def test_dice_iou():
    a = np.zeros((10, 10)); a[:5] = 1
    b = np.zeros((10, 10)); b[:, :5] = 1
    assert dice(a, a) == 1 and iou(a, b) == pytest.approx(25 / 75)
    assert dice(a, b) == pytest.approx(0.5)
    assert dice(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0


def test_accumulator_ignores_negatives_in_mean_but_counts_fp():
    acc = SegmentationAccumulator()
    gt = np.zeros((10, 10)); gt[:5] = 1
    acc.update(gt, gt)
    fp = np.ones((10, 10))
    acc.update(fp, np.zeros((10, 10)))
    s = acc.summary()
    assert s["dice_mean_pos"] == 1.0 and s["n_pos_images"] == 1
    assert s["dice_micro"] < 1.0


def test_binary_metrics():
    m = binary_metrics([1, 1, 0, 0], [0.9, 0.2, 0.6, 0.1], 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["specificity"] == 0.5 and m["roc_auc"] == 0.75
    t, f1 = best_threshold([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.1])
    assert f1 == 1.0 and 0.3 <= t <= 0.8


def test_refine_mask_scaled_keeps_shape():
    m = np.zeros((2000, 1500), np.uint8); m[100:400, 100:400] = 1; m[1000, 1000] = 1
    r = refine_mask_scaled(m, min_area=50)
    assert r.shape == m.shape and r[1000, 1000] == 0 and r[200, 200] == 1


def test_missing_weights_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FracturePredictor(tmp_path / "nope.pt")


def _samples():
    idx = pd.read_csv(ROOT / "data" / "processed" / "index.csv").set_index("image_id")
    test_ids = (ROOT / "data" / "splits" / "test.txt").read_text().split()
    sub = idx.loc[test_ids]
    return sub[sub.fractured == 1].head(3), sub[sub.fractured == 0].head(3)


@pytest.mark.skipif(not HAS_MODEL, reason="no deployed model")
def test_predict_positive_and_negative_images():
    pos, neg = _samples()
    pred = FracturePredictor(DEFAULT_WEIGHTS, device="cpu")
    for df in (pos, neg):
        for r in df.itertuples():
            img = read_image(ROOT / r.path)
            p = pred.predict(img)
            assert p.union_mask.shape == img.shape[:2]
            assert len(p.boxes) == len(p.scores) == len(p.masks)
            assert p.has_fracture == (len(p.boxes) > 0)
            assert 0.0 <= p.image_score <= 1.0
            if len(p.boxes):
                assert (p.boxes[:, [0, 2]] <= img.shape[1] + 1).all() and (p.boxes[:, [1, 3]] <= img.shape[0] + 1).all()
            out = render(img, p)
            assert out.shape[:2] == img.shape[:2]


@pytest.mark.skipif(not HAS_MODEL, reason="no deployed model")
def test_predict_grayscale_and_blank_input():
    pred = FracturePredictor(DEFAULT_WEIGHTS, device="cpu")
    blank = np.zeros((300, 200), np.uint8)
    p = pred.predict(blank)
    assert p.union_mask.shape == (300, 200)
    assert p.processed.shape == (300, 200, 3)
