import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from app_utils import (ALLOWED_TYPES, DISCLAIMER, WEIGHTS, bgr_to_rgb, encode_png,  # noqa: E402
                       get_predictor, load_uploaded, setup_page)
from preprocessing.image_preprocessing import STRATEGIES, apply_strategy  # noqa: E402
from visualization.overlays import overlay_mask  # noqa: E402

setup_page("Fracture Detection", "🩻")
st.title("🩻 Fracture Detection")
st.caption(DISCLAIMER)

if not WEIGHTS.exists():
    st.error(f"No trained model found at `{WEIGHTS.relative_to(WEIGHTS.parents[2])}`.\n\n"
             "Train and deploy one first:\n\n"
             "```\npython -m models.train_yolo --experiment exp1_original --strategy original\n"
             "python -m evaluation.evaluate_experiment --experiment exp1_original\n"
             "python -m evaluation.compare_experiments --deploy\n```")
    st.stop()

try:
    predictor = get_predictor(str(WEIGHTS), WEIGHTS.stat().st_mtime)
except Exception as e:  # noqa: BLE001
    st.error(f"The model could not be loaded: {e}")
    st.stop()

meta = predictor.meta
trained_strategy = predictor.strategy

with st.sidebar:
    st.header("Model")
    st.markdown(f"**Experiment:** `{meta.get('experiment', '?')}`  \n"
                f"**Trained with preprocessing:** `{trained_strategy}`  \n"
                f"**Device:** `{'GPU' if predictor.device != 'cpu' else 'CPU'}`")
    if meta.get("smoke_test"):
        st.warning("These weights come from a short smoke-test training run, not a fully trained model.")
    st.header("Settings")
    thr = st.slider("Decision threshold (detection confidence)", 0.05, 0.95, float(predictor.threshold), 0.01,
                    help=f"Default {predictor.threshold:.2f} was tuned for F1 on the validation split. "
                         "Lower → more sensitive, more false alarms.")
    names = list(STRATEGIES)
    strat = st.selectbox("Preprocessing", names, index=names.index(trained_strategy) if trained_strategy in names else 0,
                         help="The model performs best with the preprocessing it was trained with.")
    if strat != trained_strategy:
        st.info(f"⚠️ The model was trained on `{trained_strategy}` images; using `{strat}` changes the input "
                "distribution and may degrade results.")
    use_pp = st.checkbox("Mask post-processing", value=bool(predictor.postprocess),
                         help=f"Validation-selected: {predictor.postprocess or 'none (did not improve Dice)'}")
    show_mask = st.checkbox("Show mask overlay", True)
    show_boxes = st.checkbox("Show bounding boxes", True)

up = st.file_uploader("Upload an X-ray image (PNG, JPEG, BMP, TIFF)", type=ALLOWED_TYPES)
if up is None:
    st.info("Upload a radiograph to start.")
    st.stop()
img = load_uploaded(up)
if img is None:
    st.stop()
if min(img.shape[:2]) < 32:
    st.error("Image is too small to analyse (minimum 32 px).")
    st.stop()

col_a, col_b = st.columns(2)
col_a.image(bgr_to_rgb(img), caption=f"Original — {img.shape[1]}×{img.shape[0]} px", use_container_width=True)
col_b.image(bgr_to_rgb(apply_strategy(img, strat)), caption=f"Model input — preprocessing: {strat}",
            use_container_width=True)

if st.button("🔍 Analyse", type="primary", use_container_width=True) or st.session_state.get("last") == up.file_id:
    st.session_state["last"] = up.file_id
    try:
        with st.spinner("Running inference…"):
            pred = predictor.predict(img, threshold=thr, strategy=strat,
                                     postprocess=predictor.postprocess if use_pp else {})
    except Exception as e:  # noqa: BLE001
        st.error(f"Inference failed: {e}")
        st.stop()

    cls = "pos" if pred.has_fracture else "neg"
    icon = "🔴" if pred.has_fracture else "🟢"
    st.markdown(f'<div class="verdict {cls}">{icon} {pred.label}</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Highest detection confidence", f"{pred.image_score:.1%}")
    m2.metric("Regions above threshold", len(pred.boxes))
    m3.metric("Segmented area", f"{pred.union_mask.mean():.2%} of image")
    st.caption("The confidence is the YOLO detection score of the strongest region. It ranks images well but is "
               "**not a calibrated probability** of fracture.")

    from visualization.overlays import draw_boxes
    ann = img.copy()
    if show_mask:
        ann = overlay_mask(ann, pred.union_mask)
    if show_boxes:
        ann = draw_boxes(ann, pred.boxes, pred.scores)
    c1, c2 = st.columns(2)
    c1.image(bgr_to_rgb(img), caption="Original", use_container_width=True)
    c2.image(bgr_to_rgb(ann), caption="Annotated prediction", use_container_width=True)

    with st.expander("Segmentation mask & region details", expanded=pred.has_fracture):
        c3, c4 = st.columns([1, 1])
        c3.image((pred.union_mask * 255).astype(np.uint8), caption="Binary fracture mask", use_container_width=True)
        if len(pred.boxes):
            rows = [{"region": i + 1, "confidence": round(float(s), 3),
                     "x1": int(b[0]), "y1": int(b[1]), "x2": int(b[2]), "y2": int(b[3]),
                     "mask_pixels": int(pred.masks[i].sum()) if i < len(pred.masks) else 0}
                    for i, (b, s) in enumerate(zip(pred.boxes, pred.scores))]
            c4.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            c4.info("No region above the decision threshold.")

    stem = Path(up.name).stem
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download annotated image", encode_png(ann), f"{stem}_annotated.png", "image/png",
                       use_container_width=True)
    d2.download_button("⬇️ Download mask", encode_png((pred.union_mask * 255).astype(np.uint8)),
                       f"{stem}_mask.png", "image/png", use_container_width=True)
