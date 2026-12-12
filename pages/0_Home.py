import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app_utils import DISCLAIMER, ROOT, WEIGHTS, load_json, setup_page  # noqa: E402

setup_page("Home")

st.title("🦴 Bone Fracture Detection & Segmentation")
st.markdown("##### Deep learning (YOLO segmentation) + mathematical morphology on the FracAtlas X-ray dataset")
st.warning(DISCLAIMER)

summary = load_json(ROOT / "outputs" / "reports" / "dataset_summary.json")
meta = load_json(Path(str(WEIGHTS) + ".meta.json"))

c1, c2, c3, c4 = st.columns(4)
if summary:
    c1.metric("X-ray images", f"{summary['n_images']:,}")
    c2.metric("Fractured images", f"{summary['n_fractured']:,}")
    c3.metric("Fracture instances", f"{summary['n_instances']:,}")
else:
    c1.metric("X-ray images", "—")
    c2.metric("Fractured images", "—")
    c3.metric("Fracture instances", "—")
c4.metric("Deployed model", meta.get("experiment", "—") if meta else "not trained")

st.header("Objectives")
st.markdown("""
Given a bone radiograph, the system answers four questions:
1. **Is there a fracture?** — image-level *Fracture / No Fracture* verdict;
2. **Where?** — bounding box(es) around each suspected fracture;
3. **Which pixels?** — a segmentation mask of the fracture region;
4. **How confident?** — the detection confidence of each region.
""")

st.header("Dataset")
st.markdown("""
[FracAtlas](https://figshare.com/articles/dataset/The_dataset/22363012) (Abedeen *et al.*, *Scientific Data*, 2023) —
musculoskeletal radiographs of hand, leg, hip and shoulder with image-level labels and instance polygons for fractures.
Downloaded from the official Figshare record and audited by `dataset/inspect_dataset.py`.
""")
if summary:
    with st.expander("Dataset audit summary"):
        st.json(summary)

st.header("Workflow")
st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#2a78d6", fontname="Helvetica"];
  A [label="X-ray upload"]; B [label="Preprocessing\\n(CLAHE / morphology)"]; C [label="YOLO-seg\\n(fine-tuned)"];
  D [label="Detections\\nboxes + masks + conf"]; E [label="Mask post-processing\\n(morphology, components)"];
  F [label="Image-level verdict\\nmax conf ≥ threshold"]; G [label="Annotated result"];
  A -> B -> C -> D -> E -> G; D -> F -> G; }
""")

st.header("Model architecture")
st.markdown("""
- **Primary model:** Ultralytics YOLO segmentation, COCO-pretrained and fine-tuned with one class (`fracture`).
  The backbone extracts multi-scale features, the neck (FPN/PAN) fuses them, and the head predicts boxes, class
  confidence and mask coefficients combined with prototype masks into instance masks.
- **Image-level decision:** an image is classified *Fracture* when at least one detection exceeds a threshold tuned on
  the validation split. This score is a detection confidence, **not** a calibrated probability.
- **Baseline:** an ImageNet-pretrained CNN classifier (fracture / no fracture), for comparison with the detection-derived verdict.
""")

st.header("Pages")
st.markdown("""
| Page | Content |
|---|---|
| **Fracture Detection** | upload an X-ray and run the trained model |
| **Mathematical Morphology** | interactive lab for erosion, dilation, opening, closing, top-hat, black-hat, gradient |
| **Model Performance** | metrics, curves and experiment comparison (only experiments actually run) |
| **About** | dataset, methodology, limitations |
""")
