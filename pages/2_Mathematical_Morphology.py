import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import streamlit as st  # noqa: E402

from app_utils import ALLOWED_TYPES, bgr_to_rgb, encode_png, load_uploaded, setup_page  # noqa: E402
from preprocessing.image_preprocessing import apply_clahe  # noqa: E402
from preprocessing.morphology import (KERNEL_SHAPES, OPERATION_INFO, OPERATIONS,  # noqa: E402
                                      apply_operation, enhance, to_gray)

setup_page("Mathematical Morphology", "🔬")
st.title("🔬 Mathematical Morphology Lab")
st.caption("Explore how each morphological operator transforms an X-ray. The original image is never modified.")

up = st.file_uploader("Upload an X-ray image", type=ALLOWED_TYPES)
if up is None:
    st.info("Upload an image to start. Any grayscale or colour radiograph works.")
    with st.expander("What do the operators do?", expanded=True):
        for op in OPERATIONS:
            i = OPERATION_INFO[op]
            st.markdown(f"**{i['name']}** — `{i['formula']}`  \n{i['purpose']} *Fracture visibility:* {i['fracture_effect']}")
    st.stop()

img = load_uploaded(up)
if img is None:
    st.stop()
gray = to_gray(img)

with st.sidebar:
    st.header("Parameters")
    use_clahe = st.checkbox("Apply CLAHE first", value=False)
    clip = st.slider("CLAHE clip limit", 1.0, 6.0, 2.0, 0.5, disabled=not use_clahe)
    tiles = st.slider("CLAHE tile grid", 2, 16, 8, 1, disabled=not use_clahe)
    shape = st.selectbox("Kernel shape", list(KERNEL_SHAPES), index=1)
    ksize = st.slider("Kernel size (px, odd)", 1, 51, 7, 2)
    iters = st.slider("Iterations", 1, 5, 1)
    output_mode = st.radio("Output", ["Raw operator output", "Enhanced image (I ± operator)"],
                           help="Enhanced: top-hat / gradient are added to the image, black-hat is subtracted; "
                                "opening/closing/erosion/dilation return the filtered image.")

base = apply_clahe(gray, clip, tiles) if use_clahe else gray
h, w = base.shape
st.caption(f"Image size: {w}×{h} px — kernel {ksize}×{ksize} {shape}, {iters} iteration(s)")


def run(op):
    if output_mode.startswith("Raw"):
        out = apply_operation(base, op, ksize, shape, iters)
        if op in ("tophat", "blackhat", "gradient"):
            out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)  # display stretch only
        return out
    return enhance(base, op, ksize, shape, iters)


tab1, tab2 = st.tabs(["Single operation", "All operations side by side"])
with tab1:
    op = st.selectbox("Operation", OPERATIONS, format_func=lambda o: OPERATION_INFO[o]["name"], index=5)
    info = OPERATION_INFO[op]
    st.markdown(f"**{info['name']}** &nbsp; `{info['formula']}`  \n{info['purpose']}  \n"
                f"*Effect on fracture visibility:* {info['fracture_effect']}")
    res = run(op)
    c1, c2 = st.columns(2)
    c1.image(bgr_to_rgb(base), caption="Input" + (" (CLAHE)" if use_clahe else " (original)"), use_container_width=True)
    c2.image(res, caption=info["name"], use_container_width=True)
    st.download_button("Download processed image", encode_png(res), file_name=f"{Path(up.name).stem}_{op}.png",
                       mime="image/png")

with tab2:
    cols = st.columns(4)
    cols[0].image(base, caption="Input", use_container_width=True)
    for i, op in enumerate(OPERATIONS, start=1):
        cols[i % 4].image(run(op), caption=OPERATION_INFO[op]["name"], use_container_width=True)
    st.caption("Raw top-hat / black-hat / gradient outputs are contrast-stretched for display only.")
