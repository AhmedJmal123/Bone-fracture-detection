import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app_utils import RESULTS_DIR, ROOT, WEIGHTS, load_json, setup_page  # noqa: E402

setup_page("Model Performance", "📊")
st.title("📊 Model Performance")
st.caption("Only experiments that were actually executed are shown. Values are read from "
           "`experiments/results/` — nothing on this page is hard-coded.")

comp_path = RESULTS_DIR / "comparison.csv"
if not comp_path.exists():
    st.warning("No evaluated experiments yet. Run the training + evaluation commands from the README.")
    st.stop()

df = pd.read_csv(comp_path)
sel = load_json(RESULTS_DIR / "selection.json") or {}
deployed = (load_json(Path(str(WEIGHTS) + ".meta.json")) or {}).get("experiment")
has_test = "test_mask_map50" in df and df["test_mask_map50"].notna().any()

st.markdown(f"**Experiments run:** {len(df)} &nbsp;·&nbsp; **Selected on validation:** "
            f"`{sel.get('selected_experiment', '—')}` (criterion: {sel.get('criterion', '—')}) &nbsp;·&nbsp; "
            f"**Deployed in the app:** `{deployed or '—'}`")
if df.get("smoke_test", pd.Series(False)).fillna(False).astype(bool).any():
    st.warning("Some rows come from smoke-test runs (very short training) and are not representative.")

split = st.radio("Split", ["test", "val"] if has_test else ["val"], horizontal=True,
                 help="Thresholds and post-processing were tuned on validation; test is the held-out final score.")
p = f"{split}_"

tab_cmp, tab_exp, tab_clf = st.tabs(["Experiment comparison", "Experiment details", "Classifier baseline"])

with tab_cmp:
    st.subheader("Preprocessing comparison")
    groups = {
        "Detection (boxes)": ["box_precision", "box_recall", "box_map50", "box_map50_95"],
        "Segmentation (masks)": ["mask_precision", "mask_recall", "mask_map50", "mask_map50_95", "dice", "iou",
                                 "dice_pp", "iou_pp"],
        "Image-level classification": ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"],
    }
    for title, cols in groups.items():
        st.markdown(f"**{title}** — {split}")
        cols = [c for c in cols if p + c in df]
        t = df[["experiment", "strategy"] + [p + c for c in cols]].copy()
        t.columns = ["experiment", "strategy"] + cols
        st.dataframe(t.style.format({c: "{:.3f}" for c in cols}).highlight_max(subset=cols, color="#cfe3fb"),
                     hide_index=True, use_container_width=True)
    for name in (f"comparison_{split}_detection.png", f"comparison_{split}_cls_seg.png"):
        img = ROOT / "outputs" / "plots" / name
        if img.exists():
            st.image(str(img), use_container_width=True)
    st.download_button("⬇️ comparison.csv", comp_path.read_bytes(), "comparison.csv", "text/csv")

with tab_exp:
    exp = st.selectbox("Experiment", df.experiment.tolist(),
                       index=df.experiment.tolist().index(deployed) if deployed in df.experiment.tolist() else 0)
    m = load_json(RESULTS_DIR / exp / "eval" / "metrics.json") or {}
    block = m.get(split)
    if not block:
        st.info(f"No {split} evaluation for this experiment.")
    else:
        c = block["classification"]
        d = block["detection"]
        s = block["segmentation"]
        k = st.columns(6)
        k[0].metric("Sensitivity", f"{c['recall']:.3f}")
        k[1].metric("Specificity", f"{c['specificity']:.3f}")
        k[2].metric("F1", f"{c['f1']:.3f}")
        k[3].metric("ROC-AUC", f"{c['roc_auc']:.3f}")
        k[4].metric("Mask mAP@50", f"{d['mask_map50']:.3f}")
        k[5].metric("Dice (fracture imgs)", f"{s['dice_mean_pos']:.3f}")
        st.caption(f"Decision threshold {c['threshold']:.2f} (tuned on validation) · "
                   f"post-processing: {m['selection']['postprocess']} · epochs: {m.get('epochs_completed')}")
        ev = RESULTS_DIR / exp / "eval"
        c1, c2 = st.columns(2)
        if (ev / f"cm_{split}.png").exists():
            c1.image(str(ev / f"cm_{split}.png"), caption="Confusion matrix", use_container_width=True)
        if (ev / f"roc_{split}.png").exists():
            c2.image(str(ev / f"roc_{split}.png"), caption="ROC curve (image score = max detection conf.)",
                     use_container_width=True)
        for name, cap in (("training_curves.png", "Training vs validation losses"),
                          ("val_map_curves.png", "Validation mAP per epoch")):
            if (ev / name).exists():
                st.image(str(ev / name), caption=cap, use_container_width=True)
        with st.expander("Mask post-processing comparison (Dice / IoU on fracture images)"):
            pp = pd.DataFrame(block["segmentation_all_pp"]).T.reset_index().rename(columns={"index": "post-processing"})
            st.dataframe(pp, hide_index=True, use_container_width=True)
        if "val_threshold_sweep" in m:
            with st.expander("Validation threshold sweep"):
                st.dataframe(pd.DataFrame(m["val_threshold_sweep"]), hide_index=True, use_container_width=True)
        ex = block.get("examples") or []
        if ex:
            st.subheader("Example predictions (test)")
            st.caption("Green = ground truth, orange = prediction. TP/FN/FP/TN at the validation threshold.")
            for e in ex:
                st.image(str(ROOT / e), use_container_width=True)

with tab_clf:
    found = False
    for mp in sorted(RESULTS_DIR.glob("classifier_*/metrics.json")):
        found = True
        m = load_json(mp)
        st.subheader(mp.parent.name)
        if split in m:
            c = m[split]["classification"]
            k = st.columns(6)
            for i, key in enumerate(["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]):
                k[i].metric(key, f"{c[key]:.3f}")
            yolo_row = df[df.experiment == deployed]
            if len(yolo_row) and f"{split}_f1" in yolo_row:
                st.markdown("**Classifier vs. YOLO-derived verdict** (same split, same images)")
                cmp = pd.DataFrame({
                    "metric": ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"],
                    "CNN classifier": [c[x] for x in ["accuracy", "precision", "recall", "specificity", "f1",
                                                      "roc_auc"]],
                    f"YOLO ({deployed})": [float(yolo_row.iloc[0][f"{split}_{x}"]) for x in
                                           ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]],
                })
                st.dataframe(cmp.style.format({c: "{:.3f}" for c in cmp.columns[1:]}), hide_index=True)
        else:
            st.info(f"No {split} evaluation for this classifier.")
        c1, c2 = st.columns(2)
        if (mp.parent / f"cm_{split}.png").exists():
            c1.image(str(mp.parent / f"cm_{split}.png"), use_container_width=True)
        if (mp.parent / f"roc_{split}.png").exists():
            c2.image(str(mp.parent / f"roc_{split}.png"), use_container_width=True)
        if (mp.parent / "training_curves.png").exists():
            st.image(str(mp.parent / "training_curves.png"), use_container_width=True)
    if not found:
        st.info("The classification baseline has not been trained.")
