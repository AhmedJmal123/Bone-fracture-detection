# Bone Fracture Detection & Segmentation — FracAtlas

Deep learning (Ultralytics **YOLO11-seg**) + **mathematical morphology** for detecting and segmenting bone
fractures on musculoskeletal X-rays, with a Streamlit application.

> ⚠️ **Educational / research prototype. Not a medical device.** It must never be used for diagnosis or
> treatment decisions.

Given an X-ray, the app returns:

- an image-level verdict **Fracture / No Fracture**,
- the **confidence** of the strongest detection (a ranking score, *not* a calibrated probability),
- **bounding boxes** and a **segmentation mask** of each suspected fracture,
- a side-by-side view of the original and annotated image (downloadable).

---

## Contents

1. [Quick start (Windows)](#1-quick-start-windows)
2. [Dataset](#2-dataset)
3. [Project structure](#3-project-structure)
4. [Pipeline & commands](#4-pipeline--commands)
5. [Mathematical morphology](#5-mathematical-morphology)
6. [Models](#6-models)
7. [Evaluation protocol](#7-evaluation-protocol)
8. [Results](#8-results)
9. [Streamlit application](#9-streamlit-application)
10. [Tests](#10-tests)
11. [Limitations](#11-limitations)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Quick start (Windows)

Requirements: **Python 3.11** (64-bit), ~6 GB free disk, optional NVIDIA GPU (tested: RTX 3050 Laptop 6 GB,
driver with CUDA ≥ 12.1).

```powershell
cd bone-fracture-detection
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip

# 1) PyTorch - pick ONE line
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121   # NVIDIA GPU
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu     # CPU only

# 2) everything else
pip install -r requirements.txt

# 3) run the app (uses the trained weights in models/weights/)
streamlit run app.py
```

The app opens at <http://localhost:8501>. If `models/weights/fracture_yolo_seg.pt` is missing, the detection page
explains how to train one.

To rebuild **everything from scratch** (download → audit → labels → split → experiments):

```powershell
python -m dataset.download_dataset          # ~340 MB from Figshare, MD5-verified
python -m dataset.inspect_dataset           # audit + data/processed/index.csv
python -m dataset.convert_annotations       # COCO polygons -> YOLO-seg labels (+ visual checks)
python -m dataset.split_dataset             # stratified 70/15/15 split, leakage check
python -m visualization.preprocessing_study # galleries + fracture contrast study
python -m models.train_classifier           # EfficientNet-B0 baseline (train + val)
python experiments\run_experiments.py       # 8 YOLO experiments + selection + deploy + test (~6-7 h on RTX 3050)
python -m models.train_classifier --test    # final classifier test score
streamlit run app.py
```

---

## 2. Dataset

**FracAtlas** — Abedeen *et al.*, “FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation
of Musculoskeletal Radiographs”, *Scientific Data* (2023), doi:10.1038/s41597-023-02432-4,
[paper](https://www.nature.com/articles/s41597-023-02432-4) ·
[Figshare](https://figshare.com/articles/dataset/The_dataset/22363012) · licence **CC BY 4.0**.

`dataset/download_dataset.py` resolves the files through the public Figshare API
(`https://api.figshare.com/v2/articles/22363012`), downloads `FracAtlas.zip` with resume support, verifies the MD5
published by Figshare and extracts it to `data/raw/`.

### Raw structure (as found on disk)

```text
data/raw/FracAtlas/
├── dataset.csv                     # image_id, hand, leg, hip, shoulder, mixed, hardware, multiscan,
│                                   # fractured, fracture_count, frontal, lateral, oblique
├── images/Fractured/*.jpg          # 719 files
├── images/Non_fractured/*.jpg      # 3366 files
├── Annotations/COCO JSON/COCO_fracture_masks.json   # 719 images, 924 polygon instances, 1 category
├── Annotations/VGG JSON/           # same polygons, VGG format
├── Annotations/YOLO/*.txt          # bounding boxes ONLY (no polygons) + labels.txt
├── Annotations/PASCAL VOC/*.xml    # bounding boxes
└── Utilities/                      # coco2yolo notebook, official split of the fractured images only
```

### Audit findings (`outputs/reports/dataset_summary.json`, `dataset_issues.csv`)

| Item | Value |
|---|---|
| Unique images | **4,083** (csv rows 4,083) |
| Fractured / non-fractured | **719** / **3,364** (folders hold 719 + 3,366 files; 2 files are in both — see below. The paper reports 717 / 3,366) |
| Fracture instances (COCO polygons) | **924** (546 images with 1, 146 with 2, 17 with 3, 7 with 4, 1 with 5) |
| Corrupted images | 0 |
| Image sizes | mostly 373×454 / 454×373 (3,727); ~350 large scans (up to 2304×2880) |
| **Same file in both folders** | IMG0003375, IMG0003376 (byte-identical). csv `fractured=1` and COCO polygons present → labelled **fractured** |
| **EXIF orientation tags** | 25 images (2 fractured). COCO sizes match the EXIF-rotated image (IMG0002628: COCO 454×373, raw 373×454), so images are always loaded **with EXIF rotation applied** — the same convention as Ultralytics |
| Exact duplicates (MD5) | 12 groups / 27 images — kept, but each group is forced into a single split |
| Invalid / out-of-bounds polygons | 0 |

Why COCO? The official YOLO labels contain **boxes only**; segmentation needs the polygons from the COCO file.
The official `Utilities/Fracture Split` only covers fractured images, so a new split over all images is used.

### Processed data

| Path | Content |
|---|---|
| `data/processed/index.csv` | one row per image: path, label, region, size, MD5, duplicate group, label status |
| `data/processed/labels/*.txt` | YOLO-seg labels (`0 x1 y1 … xn yn`, normalised); **empty file for confirmed negatives** |
| `data/splits/{train,val,test}.txt` | 2,854 / 615 / 614 images (17.6 / 17.7 / 17.8 % fractured), stratified by label × body region, seed 42 |
| `data/processed/variants/<strategy>/` | preprocessed copy of the split for each strategy + `dataset.yaml` |

A fractured image whose polygons are all invalid would get **no** label file and be excluded (missing annotation ≠
negative). None occurred.

---

## 3. Project structure

```text
bone-fracture-detection/
├── app.py                      Streamlit home page
├── app_utils.py                shared UI helpers (cached model, upload decoding)
├── pages/                      1_Fracture_Detection · 2_Mathematical_Morphology · 3_Model_Performance · 4_About
├── config.yaml                 all hyper-parameters (YOLO, augmentation, classifier, experiments)
├── requirements.txt
├── dataset/
│   ├── download_dataset.py     Figshare API download + MD5 + safe extraction
│   ├── inspect_dataset.py      audit, index.csv, dataset_summary.json
│   ├── convert_annotations.py  COCO polygons -> YOLO-seg, visual checks
│   ├── split_dataset.py        stratified, duplicate-aware 70/15/15 split + leakage check
│   └── build_variant.py        materialise a preprocessed dataset per strategy
├── preprocessing/
│   ├── morphology.py           erosion, dilation, opening, closing, top-hat, black-hat, gradient, mask refinement
│   └── image_preprocessing.py  grayscale, normalisation, CLAHE, letterbox, named strategies
├── models/
│   ├── train_yolo.py           YOLO11-seg fine-tuning (GPU/CPU, early stopping, best checkpoint)
│   ├── train_classifier.py     EfficientNet-B0 / ResNet50 baseline
│   ├── inference.py            FracturePredictor (+ CLI)
│   └── weights/                deployed weights (+ .meta.json)
├── evaluation/
│   ├── classification_metrics.py · detection_metrics.py · segmentation_metrics.py
│   ├── evaluate_experiment.py  val tuning / frozen test evaluation, plots, examples
│   └── compare_experiments.py  comparison.csv, charts, selection, exp8 derivation, deploy
├── visualization/              overlays.py · charts.py · preprocessing_study.py
├── experiments/
│   ├── run_experiments.py      resumable full protocol
│   ├── configs/                derived exp8 strategy + selection
│   └── results/                one folder per run (Ultralytics outputs, eval/, metrics.json) + comparison.csv
├── tests/                      pytest unit tests + e2e_app.py (browser test)
└── outputs/                    plots/, reports/ (audit, logs, screenshots), predictions/
```

---

## 4. Pipeline & commands

| Step | Command | Output |
|---|---|---|
| Download | `python -m dataset.download_dataset` | `data/raw/` |
| Audit | `python -m dataset.inspect_dataset` | `index.csv`, `outputs/reports/dataset_summary.json` |
| Labels | `python -m dataset.convert_annotations --visualize 8` | `data/processed/labels/`, `outputs/plots/annotation_check/` |
| Split | `python -m dataset.split_dataset --seed 42` | `data/splits/` |
| Preprocessing study | `python -m visualization.preprocessing_study` | `outputs/plots/preprocessing/`, `outputs/reports/preprocessing_cnr.csv` |
| Train one experiment | `python -m models.train_yolo --experiment exp2_clahe --strategy clahe [--epochs 30]` | `experiments/results/exp2_clahe/` |
| Validate (tune threshold / post-proc.) | `python -m evaluation.evaluate_experiment --experiment exp2_clahe` | `…/eval/metrics.json` |
| Compare / deploy | `python -m evaluation.compare_experiments [--make-exp8] [--deploy]` | `comparison.csv`, `selection.json`, `models/weights/` |
| Final test | `python -m evaluation.evaluate_experiment --experiment exp2_clahe --test` | `…/eval/` (test) |
| Everything | `python experiments\run_experiments.py [--epochs N]` | all of the above |
| Classifier | `python -m models.train_classifier [--arch resnet50]` then `--test` | `experiments/results/classifier_*` |
| CLI inference | `python -m models.inference path\to\xray.jpg` | `outputs/predictions/` |

**Smoke training** (checks the pipeline in a few minutes):
`python -m models.train_yolo --experiment smoke_test --strategy original --epochs 2`

**Longer training of the selected configuration** (e.g. 100 epochs, larger model):
`python -m models.train_yolo --experiment final_long --strategy <selected> --epochs 100 --patience 25 --model yolo11s-seg.pt`
then `python -m evaluation.evaluate_experiment --experiment final_long` and copy its `best.pt` + `.meta.json`
to `models/weights/fracture_yolo_seg.pt`.

---

## 5. Mathematical morphology

`preprocessing/morphology.py` implements every operator on grayscale images with a configurable structuring
element (**rect / ellipse / cross**, any odd size) and number of **iterations**. Operators can be applied alone
(`apply_operation`), independently in batch (`apply_all`) or chained (`apply_pipeline`). The input is never modified.

| Operator | Definition | Expected effect on fracture visibility |
|---|---|---|
| Erosion | `f ⊖ B` (min) | widens dark gaps but thins cortex, removes detail |
| Dilation | `f ⊕ B` (max) | **can close** thin dark fracture lines |
| Opening | `(f ⊖ B) ⊕ B` | removes small bright noise, keeps dark lines |
| Closing | `(f ⊕ B) ⊖ B` | fills small dark gaps — may hide hairline fractures |
| White top-hat | `f − (f ∘ B)` | isolates small bright details (cortical edges) |
| Black-hat | `(f • B) − f` | isolates small dark details — fracture lines, but also joint spaces / noise |
| Gradient | `(f ⊕ B) − (f ⊖ B)` | edge strength (contours, cortical breaks) |

Supporting operations (`image_preprocessing.py`): grayscale conversion, min-max **normalisation**, **CLAHE**
(clip 2.0, 8×8 tiles), aspect-preserving **letterbox** resize.

**Resolution independence.** FracAtlas mixes 373×454 and 2304×2880 images, so kernel sizes are defined for a
640-px long side (the network input) and rescaled to each image (`scaled_kernel`, odd, ≥ 3). An 11-px element at
640 px becomes 9 px on a 454-px image and 51 px on a 2880-px one.

**Preprocessing strategies** (images only — masks/boxes are never enhanced; all strategies preserve geometry):

| # | Strategy | Definition |
|---|---|---|
| 1 | `original` | grayscale only |
| 2 | `clahe` | CLAHE |
| 3 | `clahe_opening` | CLAHE → opening (5 px @640) |
| 4 | `clahe_closing` | CLAHE → closing (5 px @640) |
| 5 | `clahe_tophat` | CLAHE, then `I + WTH(I)` (11 px @640) |
| 6 | `clahe_blackhat` | CLAHE, then `I − BTH(I)` (11 px @640) — darkens fracture-like lines |
| 7 | `clahe_gradient` | CLAHE, then `I + 0.5·∇I` (3 px @640) |
| 8 | `clahe_combo` | CLAHE + the two best morphology enhancements of 3–7 **on validation** (derived automatically, `experiments/configs/exp8_selection.json`) |

Raw top-hat / black-hat / gradient outputs are almost black images that discard anatomy; using them as additive /
subtractive *enhancements* keeps the anatomy while emphasising the targeted structures.

**Mask post-processing** (`refine_mask`): opening, closing, connected-component small-region removal, contour
extraction. Configurations are compared on validation and kept only if they improve Dice (§7).

---

## 6. Models

### YOLO11-seg (primary)

- `yolo11n-seg.pt` (COCO-pretrained, 2.8 M parameters), one class `fracture`, 640 px, batch 16, AdamW (auto),
  30 epochs with early stopping (patience 10), best checkpoint = best validation fitness (0.1·mAP50 + 0.9·mAP50-95).
  Model size *n* was chosen for a 6 GB laptop GPU and the experimental budget (8 trainings).
- Augmentation (**training split only**, geometric ops applied jointly to image, masks and boxes by Ultralytics):
  horizontal flip 0.5, rotation ±10°, translation 0.1, scale ±0.25, brightness (HSV-V) 0.3, mosaic 0.5 (disabled for
  the last 5 epochs). No vertical flips, no hue/saturation jitter, no mixup/copy-paste (could fabricate fractures).
- GPU used automatically when available, CPU fallback (batch capped at 8).
- Each `best.pt` has a `best.pt.meta.json` with the preprocessing strategy (full spec), image size, the image-level
  threshold and the post-processing chosen on validation; inference applies them automatically.

### Image-level decision

`has_fracture = max(detection confidence) ≥ threshold`. The threshold maximises F1 on the validation split. The
score is a **detection confidence, not a calibrated probability**; it is only used for ranking (ROC-AUC) and
thresholding.

### Classification baseline

EfficientNet-B0 (ImageNet-pretrained, torchvision), 384-px letterboxed input, BCE with positive-class weight
(≈ 4.7), AdamW + one-cycle LR, early stopping on validation AUC, same split. ResNet50 available with `--arch resnet50`.

---

## 7. Evaluation protocol

- One fixed split for all experiments. **Validation** is used for checkpoint selection, threshold tuning,
  post-processing selection, choosing the best preprocessing and deriving exp8. **Test** is used once, at the end,
  with everything frozen.
- **Detection**: box & mask precision, recall, mAP@50, mAP@50:95 (Ultralytics validator).
- **Segmentation**: Dice and IoU between the union of predicted masks (at the image threshold) and the union of
  ground-truth polygons, averaged over **fractured** images (`dice_mean_pos`); a micro-averaged version over all
  images (penalising masks on negatives) is also stored.
- **Classification**: accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC, confusion matrix.
- Plots per experiment: confusion matrices, ROC curves, train/val loss curves, validation mAP curves, TP/FN/FP/TN
  example overlays (`experiments/results/<exp>/eval/`). Comparison charts: `outputs/plots/comparison_*.png`.

---

## 8. Results

<!-- RESULTS:START -->
_Generated by `python -m evaluation.report` from `experiments/results/` — 8 YOLO experiments actually run (30-epoch budget each, early stopping 10)._
**Selected on validation** (criterion `val_mask_map50`, tie-break `val_roc_auc`): **`exp6_clahe_blackhat`** (strategy `clahe_blackhat`) — deployed in the app.
Experiment 8 strategy: CLAHE + blackhat + gradient (two best morphology enhancements on validation) (derived from exp6_clahe_blackhat, exp7_clahe_gradient).

### Validation
**Detection & segmentation**

| Experiment | Box mAP50 | Box mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 | Dice | IoU |
|---|---|---|---|---|---|---|---|---|
| exp1_original | 0.284 | 0.118 | 0.575 | 0.305 | 0.287 | 0.111 | 0.342 | 0.264 |
| exp2_clahe | 0.278 | 0.111 | 0.409 | 0.276 | 0.270 | 0.110 | 0.332 | 0.259 |
| exp3_clahe_opening | 0.211 | 0.068 | 0.372 | 0.211 | 0.226 | 0.078 | 0.326 | 0.253 |
| exp4_clahe_closing | 0.220 | 0.094 | 0.473 | 0.234 | 0.229 | 0.091 | 0.281 | 0.215 |
| exp5_clahe_tophat | 0.277 | 0.103 | 0.360 | 0.273 | 0.244 | 0.098 | 0.348 | 0.270 |
| exp6_clahe_blackhat | 0.333 | 0.127 | 0.521 | 0.289 | 0.315 | 0.129 | 0.375 | 0.288 |
| exp7_clahe_gradient | 0.241 | 0.102 | 0.530 | 0.273 | 0.246 | 0.099 | 0.351 | 0.265 |
| exp8_best_combination | 0.310 | 0.114 | 0.502 | 0.273 | 0.295 | 0.123 | 0.376 | 0.293 |

**Image-level classification** (score = max detection confidence)

| Experiment | Thr. | Acc. | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| exp1_original | 0.050 | 0.888 | 0.717 | 0.606 | 0.949 | 0.657 | 0.787 |
| exp2_clahe | 0.100 | 0.906 | 0.849 | 0.569 | 0.978 | 0.681 | 0.822 |
| exp3_clahe_opening | 0.050 | 0.870 | 0.644 | 0.596 | 0.929 | 0.619 | 0.775 |
| exp4_clahe_closing | 0.050 | 0.880 | 0.680 | 0.606 | 0.939 | 0.641 | 0.782 |
| exp5_clahe_tophat | 0.050 | 0.893 | 0.753 | 0.587 | 0.958 | 0.660 | 0.782 |
| exp6_clahe_blackhat | 0.050 | 0.888 | 0.679 | 0.697 | 0.929 | 0.688 | 0.828 |
| exp7_clahe_gradient | 0.050 | 0.863 | 0.597 | 0.706 | 0.897 | 0.647 | 0.819 |
| exp8_best_combination | 0.050 | 0.902 | 0.729 | 0.716 | 0.943 | 0.722 | 0.839 |

### Test (held out, thresholds frozen from validation)
**Detection & segmentation**

| Experiment | Box mAP50 | Box mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 | Dice | IoU |
|---|---|---|---|---|---|---|---|---|
| exp1_original | 0.308 | 0.134 | 0.436 | 0.285 | 0.293 | 0.112 | 0.411 | 0.308 |
| exp2_clahe | 0.326 | 0.136 | 0.390 | 0.331 | 0.294 | 0.111 | 0.401 | 0.311 |
| exp3_clahe_opening | 0.219 | 0.086 | 0.418 | 0.212 | 0.228 | 0.077 | 0.352 | 0.263 |
| exp4_clahe_closing | 0.256 | 0.104 | 0.584 | 0.199 | 0.246 | 0.096 | 0.363 | 0.272 |
| exp5_clahe_tophat | 0.311 | 0.116 | 0.457 | 0.311 | 0.294 | 0.094 | 0.439 | 0.337 |
| exp6_clahe_blackhat | 0.305 | 0.134 | 0.526 | 0.298 | 0.315 | 0.116 | 0.417 | 0.318 |
| exp7_clahe_gradient | 0.277 | 0.124 | 0.439 | 0.278 | 0.258 | 0.099 | 0.402 | 0.308 |
| exp8_best_combination | 0.301 | 0.118 | 0.400 | 0.331 | 0.307 | 0.101 | 0.429 | 0.327 |

**Image-level classification** (score = max detection confidence)

| Experiment | Thr. | Acc. | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| exp1_original | 0.050 | 0.907 | 0.724 | 0.771 | 0.937 | 0.747 | 0.866 |
| exp2_clahe | 0.100 | 0.901 | 0.761 | 0.642 | 0.956 | 0.697 | 0.865 |
| exp3_clahe_opening | 0.050 | 0.878 | 0.647 | 0.688 | 0.919 | 0.667 | 0.817 |
| exp4_clahe_closing | 0.050 | 0.881 | 0.655 | 0.697 | 0.921 | 0.676 | 0.829 |
| exp5_clahe_tophat | 0.050 | 0.907 | 0.720 | 0.780 | 0.935 | 0.749 | 0.874 |
| exp6_clahe_blackhat | 0.050 | 0.886 | 0.656 | 0.752 | 0.915 | 0.701 | 0.855 |
| exp7_clahe_gradient | 0.050 | 0.863 | 0.593 | 0.734 | 0.891 | 0.656 | 0.839 |
| exp8_best_combination | 0.050 | 0.891 | 0.681 | 0.725 | 0.927 | 0.702 | 0.843 |

### Classification baseline vs YOLO-derived verdict

| Model | Split | Thr. | Acc. | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| classifier_efficientnet_b0_original | val | 0.91 | 0.928 | 0.810 | 0.780 | 0.960 | 0.794 | 0.929 |
| classifier_efficientnet_b0_original | test | 0.91 | 0.912 | 0.735 | 0.789 | 0.939 | 0.761 | 0.927 |
| YOLO `exp6_clahe_blackhat` | val | 0.05 | 0.888 | 0.679 | 0.697 | 0.929 | 0.688 | 0.828 |
| YOLO `exp6_clahe_blackhat` | test | 0.05 | 0.886 | 0.656 | 0.752 | 0.915 | 0.701 | 0.855 |

### Bootstrap 95 % confidence intervals (test, 2,000 resamples of images)

| Model | F1 | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|
| exp1_original | 0.747 [0.678, 0.808] | 0.771 [0.687, 0.846] | 0.937 [0.914, 0.957] | 0.866 [0.822, 0.906] |
| exp2_clahe | 0.697 [0.617, 0.765] | 0.642 [0.548, 0.731] | 0.956 [0.938, 0.974] | 0.865 [0.822, 0.906] |
| exp3_clahe_opening | 0.667 [0.589, 0.732] | 0.688 [0.602, 0.773] | 0.919 [0.894, 0.942] | 0.817 [0.771, 0.862] |
| exp4_clahe_closing | 0.676 [0.598, 0.744] | 0.697 [0.611, 0.784] | 0.921 [0.896, 0.942] | 0.829 [0.781, 0.876] |
| exp5_clahe_tophat | 0.749 [0.680, 0.810] | 0.780 [0.698, 0.856] | 0.935 [0.914, 0.954] | 0.874 [0.831, 0.913] |
| exp6_clahe_blackhat | 0.701 [0.627, 0.763] | 0.752 [0.663, 0.832] | 0.915 [0.889, 0.937] | 0.855 [0.808, 0.897] |
| exp7_clahe_gradient | 0.656 [0.581, 0.724] | 0.734 [0.648, 0.813] | 0.891 [0.864, 0.916] | 0.839 [0.792, 0.883] |
| exp8_best_combination | 0.702 [0.625, 0.765] | 0.725 [0.637, 0.806] | 0.927 [0.903, 0.948] | 0.843 [0.795, 0.886] |
| classifier_efficientnet_b0_original | 0.761 [0.693, 0.818] | 0.789 [0.711, 0.861] | 0.939 [0.916, 0.959] | 0.927 [0.894, 0.954] |

### Mask post-processing (validation Dice on fractured images)

| Experiment | none | open3 | close7 | minarea100 | close7_minarea100 | kept |
|---|---|---|---|---|---|---|
| exp1_original | 0.342 | 0.342 | 0.341 | 0.342 | 0.342 | none |
| exp2_clahe | 0.332 | 0.332 | 0.331 | 0.332 | 0.332 | none |
| exp3_clahe_opening | 0.326 | 0.327 | 0.326 | 0.327 | 0.327 | none |
| exp4_clahe_closing | 0.281 | 0.281 | 0.280 | 0.281 | 0.280 | none |
| exp5_clahe_tophat | 0.348 | 0.349 | 0.347 | 0.349 | 0.347 | minarea100 |
| exp6_clahe_blackhat | 0.375 | 0.376 | 0.374 | 0.375 | 0.375 | none |
| exp7_clahe_gradient | 0.351 | 0.351 | 0.351 | 0.351 | 0.351 | none |
| exp8_best_combination | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 | none |

Charts: `outputs/plots/comparison_*.png`; per-experiment confusion matrices, ROC curves, training curves and TP/FN/FP/TN examples in `experiments/results/<exp>/eval/`.

<!-- RESULTS:END -->

### Interpretation

- **Morphology matters, in both directions.** CLAHE + black-hat (exp6) gave the best fracture localisation on
  validation (mask mAP50 0.315 vs 0.287 for raw images) and kept the best mask mAP50 on the held-out test set (0.315).
  Opening (exp3) and closing (exp4) were consistently the **worst** strategies on both splits — consistent with the
  hypothesis that they smooth away or fill thin fracture lines.
- **A contrast proxy is not a predictor of usefulness.** Before training, black-hat had the *lowest* fracture
  contrast-to-noise ratio (`outputs/reports/preprocessing_cnr.csv`) yet produced the best detector.
- **Differences between the best strategies are small relative to sampling noise.** Validation has only 128 fracture
  instances; on test, exp1/exp5/exp6/exp8 have overlapping bootstrap intervals for F1 and ROC-AUC. Only the gap to
  opening/closing is clear. Exp6 was deployed because it won the criterion fixed *before* looking at test data — not
  because it is significantly better than every alternative.
- **Image-level classification:** the dedicated EfficientNet-B0 classifier ranks images better (test ROC-AUC 0.927
  [0.894, 0.954]) than any YOLO-derived score (best 0.874), at similar F1. YOLO's advantage is that it says *where*.
  A product would combine both (classifier for the verdict, YOLO-seg for localisation).
- **Segmentation quality is modest** (test Dice 0.35–0.44 on fractured images, 0.417 for the deployed model): fractures are small and the
  polygons are coarse. Morphological post-processing of predicted masks changed Dice by ≤ 0.001 and was therefore
  not applied, except for exp5 where small-region removal gave a marginal gain.
- **Under-trained:** the best checkpoint was the last epoch in 7/8 runs, so a longer training of the selected
  configuration should improve all numbers (see §4).
- The tuned image threshold sits at the lowest grid value (0.05) in 7/8 runs: the nano model is under-confident.

---

## 9. Streamlit application

```powershell
streamlit run app.py
```

| Page | What it does |
|---|---|
| Home | objectives, dataset audit numbers, workflow diagram, architecture |
| Fracture Detection | upload → preview → choose preprocessing / threshold / post-processing → verdict, confidence, boxes, mask, side-by-side, downloads (annotated image, mask). Invalid files, missing weights and inference errors are reported in the UI |
| Mathematical Morphology | upload → any operator, kernel shape/size, iterations, optional CLAHE, raw vs enhanced output; all operators side by side |
| Model Performance | all metrics, confusion matrices, ROC, training curves, comparison charts, post-processing comparison, classifier vs YOLO — read from `experiments/results`, only for runs that exist |
| About | dataset, methodology, morphology, YOLO-seg, limitations, disclaimer |

---

## 10. Tests

```powershell
python -m pytest tests -q          # unit tests (morphology, annotation conversion, split, metrics, inference)
python tests\e2e_app.py            # browser end-to-end test (needs: pip install playwright==1.48.0; python -m playwright install chromium)
```

---

## 11. Limitations

- ~700 fractured images; fractures are often small and subtle. Polygons are coarse and the authors acknowledge
  possible labelling errors.
- Single source (three hospitals in Bangladesh); no external validation.
- Laptop-GPU budget: nano model, 30 epochs per experiment. Numbers are a fair *comparison* of preprocessing strategies,
  not the ceiling of what YOLO-seg can achieve on FracAtlas.
- Detection confidence is not calibrated; thresholds come from a 615-image validation split.
- Exact duplicates were found only at byte level; near-duplicates (re-encoded/cropped copies) were not searched.
- Not clinically validated — **not a diagnostic tool**.

---

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is False | install the CUDA wheel (`--index-url …/cu121`) and an up-to-date NVIDIA driver; otherwise training runs on CPU (very slow — use `--epochs 5 --imgsz 480`) |
| Training sits at 0 % GPU for several minutes at start | normal on Windows: DataLoader workers are spawned processes that re-import torch/ultralytics. Reduce with `workers: 2` in `config.yaml` |
| CUDA out of memory | `--batch 8` (or set `batch` in `config.yaml`) |
| Out of RAM while “Caching images” | set `cache: false` in `config.yaml` |
| Detection page says “No trained model found” | run the protocol, or `python -m evaluation.compare_experiments --deploy` after at least one evaluated experiment |
| Download fails / is blocked | download `FracAtlas.zip` manually from the Figshare page into `data/raw/` and run `python -m dataset.download_dataset` again (it verifies the MD5 and extracts) |
| Paths with accents / spaces | supported (images are read through `np.fromfile` + `cv2.imdecode`) |
| `streamlit` not found | activate the venv: `.venv\Scripts\activate` |

---

### Citation

Abedeen, I., Rahman, M.A., Prottyasha, F.Z. *et al.* FracAtlas: A Dataset for Fracture Classification,
Localization and Segmentation of Musculoskeletal Radiographs. *Scientific Data* (2023).
https://doi.org/10.1038/s41597-023-02432-4 · Dataset: https://doi.org/10.6084/m9.figshare.22363012
