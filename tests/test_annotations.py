from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dataset.convert_annotations import (LABEL_DIR, convert, parse_yolo_seg, polygon_to_yolo,
                                         yolo_line)
from dataset.inspect_dataset import INDEX_CSV, coco_polygons, polygon_issues
from dataset.split_dataset import SPLIT_DIR, check_leakage, make_split


def test_polygon_normalisation():
    poly = np.array([[0, 0], [200, 0], [200, 100], [0, 100]], float)
    yp = polygon_to_yolo(poly, 400, 200)
    assert np.allclose(yp, [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]])


def test_polygon_clipped_to_image():
    poly = np.array([[-10, -10], [500, 0], [500, 300], [0, 300]], float)
    yp = polygon_to_yolo(poly, 400, 200)
    assert yp.min() >= 0 and yp.max() <= 1


def test_degenerate_polygons_rejected():
    assert polygon_to_yolo(np.array([[1, 1], [2, 2]], float), 100, 100) is None
    assert polygon_to_yolo(np.array([[1, 1], [2, 2], [3, 3]], float), 100, 100) is None  # collinear


def test_roundtrip(tmp_path):
    poly = np.array([[10, 20], [110, 25], [100, 90], [15, 80]], float)
    f = tmp_path / "x.txt"
    f.write_text(yolo_line(polygon_to_yolo(poly, 200, 100)) + "\n" +
                 yolo_line(polygon_to_yolo(poly + 50, 200, 100)) + "\n")
    back = parse_yolo_seg(f, 200, 100)
    assert len(back) == 2
    assert np.allclose(back[0], poly, atol=1e-3)


def test_coco_polygon_parsing_and_issues():
    ann = {"segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]]}
    p = coco_polygons(ann)[0]
    assert p.shape == (4, 2)
    assert polygon_issues(p, 20, 20) == []
    assert "polygon_out_of_bounds" in polygon_issues(p + 15, 20, 20)
    with pytest.raises(ValueError):
        coco_polygons({"segmentation": {"counts": [], "size": [1, 1]}})


def test_convert_negative_positive_and_missing(tmp_path):
    index = pd.DataFrame([
        {"image_id": "a.jpg", "fractured": 0, "width": 100, "height": 100},
        {"image_id": "b.jpg", "fractured": 1, "width": 100, "height": 100},
        {"image_id": "c.jpg", "fractured": 1, "width": 100, "height": 100},  # no annotation
    ])
    coco = {"images": [{"id": 1, "file_name": "b.jpg"}, {"id": 2, "file_name": "c.jpg"}],
            "annotations": [
                {"id": 0, "image_id": 1, "segmentation": [[10, 10, 50, 10, 50, 50]]},
                {"id": 1, "image_id": 1, "segmentation": [[60, 60, 90, 60, 90, 90]]},
                {"id": 2, "image_id": 2, "segmentation": [[1, 1, 2, 2]]},  # invalid
            ]}
    out = convert(index, coco, tmp_path)
    assert (tmp_path / "a.txt").read_text() == ""                      # confirmed negative
    assert len((tmp_path / "b.txt").read_text().strip().splitlines()) == 2  # multi-instance
    assert not (tmp_path / "c.txt").exists()                          # missing != negative
    assert list(out.label_status) == ["negative", "positive", "excluded_no_valid_polygon"]


def test_split_stratified_and_duplicates_grouped():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"image_id": [f"i{i}" for i in range(n)], "fractured": (rng.random(n) < 0.2).astype(int),
                       "region": rng.choice(["hand", "leg"], n), "label_status": "negative",
                       "dup_group": -1, "md5": [f"h{i}" for i in range(n)]})
    df.loc[df.fractured == 1, "label_status"] = "positive"
    df.loc[[0, 1, 2], "dup_group"] = 0
    df.loc[[0, 1, 2], "md5"] = "same"
    sp = make_split(df, seed=1)
    assert sum(len(v) for v in sp.values()) == n
    assert abs(len(sp["train"]) / n - 0.70) < 0.03
    leak = check_leakage(df, sp)
    assert not leak["image_id_overlap"] and not leak["duplicate_content_across_splits"]


@pytest.mark.skipif(not INDEX_CSV.exists() or not (SPLIT_DIR / "train.txt").exists(),
                    reason="dataset not prepared")
def test_prepared_dataset_consistency():
    index = pd.read_csv(INDEX_CSV).set_index("image_id")
    for s in ("train", "val", "test"):
        for image_id in (SPLIT_DIR / f"{s}.txt").read_text().split():
            lbl = LABEL_DIR / f"{Path(image_id).stem}.txt"
            assert lbl.exists()
            txt = lbl.read_text().strip()
            if index.loc[image_id, "fractured"] == 0:
                assert txt == "", f"negative image with label: {image_id}"
            else:
                assert txt, f"positive image without polygons: {image_id}"
