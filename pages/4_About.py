import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app_utils import DISCLAIMER, setup_page  # noqa: E402

setup_page("About", "ℹ️")
st.title("ℹ️ About this project")
st.warning(DISCLAIMER)

st.header("FracAtlas")
st.markdown("""
**FracAtlas** (Abedeen *et al.*, *Scientific Data* 2023, [paper](https://www.nature.com/articles/s41597-023-02432-4),
[dataset](https://figshare.com/articles/dataset/The_dataset/22363012), licence **CC BY 4.0**) is a collection of
musculoskeletal radiographs (hand, leg, hip, shoulder) collected from three hospitals in Bangladesh. Every image has an
image-level fractured / non-fractured label; fractured images additionally have instance annotations (polygons and
boxes) exported in COCO, VGG, YOLO and Pascal VOC formats. The authors note that labelling errors are possible.
""")

st.header("Methodology")
st.markdown("""
1. **Download & audit** — the archive is fetched from the Figshare API, checksum-verified, and inspected (image/label
   consistency, corrupt files, exact duplicates via MD5).
2. **Annotation conversion** — COCO polygons → YOLO-segmentation format (normalised, clipped to the image, one line per
   fracture instance). Images labelled *non-fractured* get an **empty** label file (a confirmed negative).
3. **Stratified split** 70 / 15 / 15 (seeded), identical for every experiment; duplicate images are kept in the same split.
4. **Preprocessing strategies** (original, CLAHE, CLAHE + opening / closing / top-hat / black-hat / gradient) are applied
   to *images only*, never to masks. All are intensity-only, so annotations stay valid.
5. **YOLO segmentation** (Ultralytics, COCO-pretrained, fine-tuned) is trained once per strategy with the same
   hyper-parameters; geometric augmentation (flip, small rotation, scale, translation) is applied jointly to
   images and masks by the data loader, on the training split only.
6. **Evaluation** — detection (P, R, mAP50, mAP50-95), segmentation (Dice, IoU) and image-level classification
   (accuracy, sensitivity, specificity, F1, ROC-AUC). The image-level decision threshold and the mask post-processing are
   chosen on the **validation** split; the **test** split is used once for the final numbers.
""")

st.header("Mathematical morphology")
st.markdown("""
Morphology probes an image with a small shape (the *structuring element* B). For grayscale images:

| Operator | Definition | Typical effect on an X-ray |
|---|---|---|
| Erosion | min over B | shrinks bright bone, widens dark gaps |
| Dilation | max over B | grows bone, can **close** thin fracture lines |
| Opening | erosion → dilation | removes small bright noise |
| Closing | dilation → erosion | fills small dark gaps (risk: hides hairline fractures) |
| White top-hat | f − opening(f) | isolates small bright details (cortex edges) |
| Black-hat | closing(f) − f | isolates small dark details (**fracture lines**, but also joint spaces) |
| Gradient | dilation − erosion | edge strength (contours, cortical breaks) |

**CLAHE** (Contrast-Limited Adaptive Histogram Equalisation) boosts local contrast tile by tile while limiting noise
amplification. None of these operators is guaranteed to help a CNN — which is why each was evaluated experimentally.
Morphology is also used after prediction to clean the mask (opening, closing, small-component removal), and kept only if it
improves validation Dice.
""")

st.header("YOLO segmentation")
st.markdown("""
Ultralytics YOLO-seg is a one-stage detector with an extra mask branch: the network predicts boxes, a class score and a set
of mask coefficients per detection, which are combined with shared *prototype masks* to produce an instance mask. One class
is used: `fracture`. The image-level verdict is **derived**: an image is "Fracture" if at least one detection exceeds the
decision threshold. The reported confidence is the highest detection confidence — a ranking score, **not** a calibrated
probability of fracture.
""")

st.header("Limitations")
st.markdown("""
- Small dataset (~700 fractured images); fractures are often tiny and subtle, so localisation quality is modest.
- Single-source population (3 hospitals in Bangladesh) — performance on other scanners / populations is unknown.
- Annotation noise acknowledged by the dataset authors; ground-truth polygons are coarse.
- Hardware-limited training budget (laptop GPU); results would likely improve with larger models / longer training.
- Detection confidence is not calibrated; thresholds were tuned on a small validation split.
- Never validated clinically. **Not a diagnostic tool.**
""")
