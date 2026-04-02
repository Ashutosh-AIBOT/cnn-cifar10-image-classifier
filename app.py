import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

from dashboard_core import get_metrics, get_training_curves, predict_image
from path_utils import CHARTS

import utils.transport
import utils.session
st.set_page_config(page_title="CNN CIFAR-10 Classifier", layout="wide")
st.title("CIFAR-10 Image Classifier")
st.caption("Runtime does inference only (no training in app).")

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
if uploaded is not None:
    img = Image.open(uploaded).convert("RGB").resize((32, 32))
    st.image(img, caption="Uploaded image (resized to 32x32)", width=220)

    label, conf, probs, classes = predict_image(img)
    st.subheader(f"Prediction: {label}")
    st.progress(int(conf * 100))
    st.write(f"Confidence: **{conf:.3f}**")

    prob_df = pd.DataFrame({"class": classes, "probability": probs})
    st.bar_chart(prob_df.set_index("class"))

    gradcam_path = CHARTS / "gradcam_examples.png"
    if gradcam_path.exists():
        st.image(str(gradcam_path), caption="Grad-CAM examples (from evaluation notebook)")

tabs = st.tabs(["Training Curves", "Per-class Accuracy", "Confusion Matrix", "Model & Metric Guide"])

with tabs[0]:
    hist = get_training_curves()
    if hist:
        x = np.arange(1, len(hist["train_loss"]) + 1)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(x, hist["train_loss"], label="train")
        ax[0].plot(x, hist["val_loss"], label="val")
        ax[0].set_title("Loss")
        ax[0].legend()
        ax[1].plot(x, hist["train_acc"], label="train")
        ax[1].plot(x, hist["val_acc"], label="val")
        ax[1].set_title("Accuracy")
        ax[1].legend()
        st.pyplot(fig)
    else:
        st.info("Run notebook 02 to generate training curves.")

with tabs[1]:
    m = get_metrics()
    if m and "per_class_accuracy" in m:
        d = pd.DataFrame({"class": list(m["per_class_accuracy"].keys()), "accuracy": list(m["per_class_accuracy"].values())})
        st.bar_chart(d.set_index("class"))
    else:
        st.info("Run notebook 03 to generate per-class metrics.")

with tabs[2]:
    p = CHARTS / "confusion_matrix.png"
    if p.exists():
        st.image(str(p), caption="Confusion Matrix")
    else:
        st.info("Run notebook 03 to generate confusion matrix chart.")

with tabs[3]:
    st.code(
        "Conv2d(3,32,3,pad=1) -> BN -> ReLU -> MaxPool\n"
        "Conv2d(32,64,3,pad=1) -> BN -> ReLU -> MaxPool\n"
        "Conv2d(64,128,3,pad=1) -> BN -> ReLU -> MaxPool\n"
        "Flatten -> Linear(2048,256) -> Dropout(0.5) -> Linear(256,10)",
        language="text",
    )
    st.markdown("### Why this preprocessing and model setup")
    st.success("Normalization (mean/std) stabilizes training and improves convergence for CNNs.")
    st.info("RandomCrop + HorizontalFlip are chosen for CIFAR-10 to improve generalization.")
    st.warning("No scaler/encoder like tabular data is needed; image tensors use channel normalization instead.")
    st.markdown("### Metric direction")
    st.write("- Accuracy: higher is better")
    st.write("- Per-class accuracy: higher is better")
    st.write("- Cross-entropy loss: lower is better")
