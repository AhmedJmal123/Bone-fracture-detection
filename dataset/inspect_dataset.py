
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "FracAtlas"
COCO_PATH = RAW / "Annotations" / "COCO JSON" / "COCO_fracture_masks.json"
INDEX_CSV = ROOT / "data" / "processed" / "index.csv"
REPORT_DIR = ROOT / "outputs" / "reports"
REGIONS = ["hand", "leg", "hip", "shoulder", "mixed"]


def load_coco(path: Path = COCO_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def coco_polygons(ann: dict) -> list[np.ndarray]:
    """Return the polygons of a COCO annotation as (K, 2) float arrays.

    FracAtlas stores ``segmentation`` as a list of flat [x1, y1, x2, y2, ...] lists.
    RLE dicts are rejected explicitly (not present in this dataset).
    """
    seg = ann.get("segmentation")
    if isinstance(seg, dict):
        raise ValueError("RLE segmentation is not supported")
    if not seg:
        return []
    if isinstance(seg[0], (int, float)):  # a single flat polygon
        seg = [seg]
    return [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in seg if len(p) >= 2]


def polygon_issues(poly: np.ndarray, w: int, h: int, tol: float = 1.0) -> list[str]:
    issues = []
    if len(poly) < 3:
        issues.append("polygon_lt_3_points")
        return issues
    area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
    if area <= 1.0:
        issues.append("polygon_zero_area")
    if (poly[:, 0].min() < -tol or poly[:, 1].min() < -tol or poly[:, 0].max() > w + tol
            or poly[:, 1].max() > h + tol):
        issues.append("polygon_out_of_bounds")
    return issues


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def name_in_csv_fractured(meta: pd.DataFrame, name: str) -> bool:
    row = meta.loc[meta["image_id"] == name, "fractured"]
    return bool(len(row) and int(row.iloc[0]) == 1)


def exif_orientation(path: Path) -> int:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.getexif().get(274, 1) or 1)
    except Exception:  # noqa: BLE001
        return 1


def main() -> int:
    if not RAW.exists():
        print(f"Raw dataset not found at {RAW}. Run: python -m dataset.download_dataset")
        return 1
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    issues: list[dict] = []

    def issue(image_id, kind, detail=""):
        issues.append({"image_id": image_id, "issue": kind, "detail": str(detail)})

    meta = pd.read_csv(RAW / "dataset.csv")
    meta_ids = set(meta["image_id"])
    dup_rows = meta["image_id"].duplicated().sum()

    coco = load_coco()
    coco_imgs = {im["file_name"]: im for im in coco["images"]}
    anns_by_img = defaultdict(list)
    id2name = {im["id"]: im["file_name"] for im in coco["images"]}
    for a in coco["annotations"]:
        anns_by_img[id2name[a["image_id"]]].append(a)

    files: dict[str, tuple[Path, int]] = {}
    for folder, label in (("Fractured", 1), ("Non_fractured", 0)):
        for p in sorted((RAW / "images" / folder).glob("*")):
            if not p.is_file():
                continue
            if p.name in files:
                # Same file name in both folders: resolve by majority vote of the three
                # independent sources (folder, csv flag, COCO annotation presence).
                same = md5_file(p) == md5_file(files[p.name][0])
                votes = [1 if name_in_csv_fractured(meta, p.name) else 0, int(p.name in anns_by_img)]
                resolved = int(all(votes))  # fractured only if csv AND COCO both say so
                issue(p.name, "image_in_both_folders",
                      f"identical={same} csv_fractured={votes[0]} coco_annotated={votes[1]} -> label={resolved}")
                files[p.name] = (RAW / "images" / ("Fractured" if resolved else "Non_fractured") / p.name, resolved)
                continue
            files[p.name] = (p, label)

    for name in sorted(set(files) - meta_ids):
        issue(name, "image_missing_from_csv", files[name][0].parent.name)
    for name in sorted(meta_ids - set(files)):
        issue(name, "csv_row_without_image")
    for name in sorted(set(coco_imgs) - set(files)):
        issue(name, "coco_image_without_file")

    meta = meta.set_index("image_id")
    rows, md5s = [], defaultdict(list)
    n = len(files)
    for i, (name, (path, folder_label)) in enumerate(sorted(files.items()), 1):
        if i % 500 == 0:
            print(f"[inspect] {i}/{n}", flush=True)
        raw = np.fromfile(str(path), np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)          # EXIF orientation applied
        if img is None:
            issue(name, "corrupted_image")
            continue
        h, w = img.shape[:2]
        hdr = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        channels = 1 if hdr.ndim == 2 else hdr.shape[2]
        orient = exif_orientation(path)
        if orient != 1:
            issue(name, "exif_orientation_applied", orient)
        digest = md5_file(path)
        md5s[digest].append(name)

        in_csv = name in meta.index
        csv_label = int(meta.loc[name, "fractured"]) if in_csv else None
        csv_count = int(meta.loc[name, "fracture_count"]) if in_csv else None
        anns = anns_by_img.get(name, [])
        n_inst = len(anns)

        if csv_label is not None and csv_label != folder_label:
            issue(name, "csv_label_vs_folder_mismatch", f"csv={csv_label} folder={folder_label}")
        if folder_label == 1 and name not in coco_imgs:
            issue(name, "fractured_without_coco_entry")
        if folder_label == 0 and n_inst:
            issue(name, "non_fractured_with_annotations", n_inst)
        if folder_label == 1 and n_inst == 0:
            issue(name, "fractured_without_annotations")
        if csv_count is not None and folder_label == 1 and csv_count != n_inst:
            issue(name, "fracture_count_vs_coco_mismatch", f"csv={csv_count} coco={n_inst}")
        if name in coco_imgs:
            ci = coco_imgs[name]
            if (ci["width"], ci["height"]) != (w, h):
                issue(name, "coco_size_mismatch", f"coco={ci['width']}x{ci['height']} real={w}x{h}")
        n_bad_poly = 0
        for a in anns:
            for poly in coco_polygons(a):
                for k in polygon_issues(poly, w, h):
                    issue(name, k, f"ann_id={a['id']}")
                    n_bad_poly += 1

        region = "unknown"
        if in_csv:
            flags = [r for r in REGIONS if int(meta.loc[name, r]) == 1]
            region = flags[0] if len(flags) == 1 else ("mixed" if flags else "unknown")
        rows.append({
            "image_id": name, "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "fractured": folder_label, "csv_fractured": csv_label, "n_instances": n_inst,
            "csv_fracture_count": csv_count, "width": w, "height": h, "channels": channels,
            "region": region, "md5": digest, "in_csv": in_csv, "exif_orientation": orient,
            "hardware": int(meta.loc[name, "hardware"]) if in_csv else None,
        })

    dup_groups = [v for v in md5s.values() if len(v) > 1]
    for g in dup_groups:
        for name in g:
            issue(name, "exact_duplicate", "|".join(g))

    df = pd.DataFrame(rows)
    # duplicate group id -> used by the splitter to keep duplicates together
    group_of = {name: gi for gi, g in enumerate(dup_groups) for name in g}
    df["dup_group"] = df["image_id"].map(group_of).fillna(-1).astype(int)
    for gi, g in df[df.dup_group >= 0].groupby("dup_group"):
        if g.fractured.nunique() > 1 or g.n_instances.nunique() > 1:
            for name in g.image_id:
                issue(name, "duplicate_group_label_conflict", f"group={gi}")
    # usable label: folder label (corroborated by csv + COCO in the audit)
    df.to_csv(INDEX_CSV, index=False)

    issue_df = pd.DataFrame(issues, columns=["image_id", "issue", "detail"])
    issue_df.to_csv(REPORT_DIR / "dataset_issues.csv", index=False)
    pos = df[df.fractured == 1]
    summary = {
        "source": "https://figshare.com/articles/dataset/The_dataset/22363012",
        "n_image_files": n,
        "n_csv_rows": int(len(meta)),
        "n_duplicate_csv_rows": int(dup_rows),
        "n_images": int(len(df)),
        "n_fractured": int(len(pos)),
        "n_non_fractured": int((df.fractured == 0).sum()),
        "n_instances": int(df.n_instances.sum()),
        "n_coco_images": len(coco_imgs),
        "n_coco_annotations": len(coco["annotations"]),
        "coco_categories": coco["categories"],
        "instances_per_fractured_image": {str(k): int(v) for k, v in sorted(Counter(pos.n_instances).items())},
        "regions": {k: int(v) for k, v in df.region.value_counts().items()},
        "regions_fractured": {k: int(v) for k, v in pos.region.value_counts().items()},
        "image_sizes_top5": {f"{w}x{h}": int(c) for (w, h), c in
                             Counter(zip(df.width, df.height)).most_common(5)},
        "channels": {str(k): int(v) for k, v in df.channels.value_counts().items()},
        "n_exact_duplicate_groups": len(dup_groups),
        "n_images_in_duplicate_groups": int(sum(len(g) for g in dup_groups)),
        "issues": {k: int(v) for k, v in issue_df.issue.value_counts().items()},
        "annotation_formats_available": sorted(p.name for p in (RAW / "Annotations").iterdir()),
        "notes": [
            "Official YOLO labels are bounding boxes only; segmentation labels are generated from COCO polygons.",
            "Utilities/Fracture Split covers fractured images only, so a new stratified split over all images is used.",
        ],
    }
    (REPORT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "coco_categories"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
