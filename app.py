# --------------------------------------------------------------
#  Retinal Disease Diagnosis – Streamlit + EfficientNet + Grad-CAM
# --------------------------------------------------------------

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
import numpy as np
import cv2
from PIL import Image
import pandas as pd
import os

# --------------------------- CONFIG ---------------------------
st.set_page_config(page_title="Retinal Disease Diagnosis", layout="wide")
st.title("Retinal Disease Diagnosis (EfficientNetB0 – 81 % AUC)")

CLASS_NAMES = ['N', 'D', 'G', 'C', 'A', 'H', 'M', 'O']
CLASS_LABELS = {
    'N': 'Normal',
    'D': 'Diabetic Retinopathy',
    'G': 'Glaucoma',
    'C': 'Cataract',
    'A': 'Age-related Macular Degeneration (AMD)',
    'H': 'Hypertension',
    'M': 'Pathological Myopia',
    'O': 'Other Diseases/Abnormalities'
}

# -------------------------- MODEL ---------------------------
@st.cache_resource
def load_my_model():
    path = "efficientnet_weighted_model.keras"
    if not os.path.exists(path):
        st.error(f"Model file `{path}` not found in the app folder.")
        return None
    try:
        model = load_model(path)
        st.success("Model loaded")
        return model
    except Exception as e:
        st.error(f"Load error: {e}")
        return None

model = load_my_model()

# ----------------------- GRAD-CAM -------------------------
def make_gradcam_heatmap(img_array, model, last_conv_name="top_conv"):
    """Grad-CAM for EfficientNetB0 (sigmoid output)."""
    try:
        base = model.get_layer("efficientnetb0")
        last_conv = base.get_layer(last_conv_name)          # <-- correct conv layer

        # Sub-model up to the last conv layer
        conv_model = Model(inputs=base.input, outputs=last_conv.output)

        # Layers after the conv (they have the _1 suffix in your saved model)
        gap = model.get_layer("global_average_pooling2d_1")
        dense = model.get_layer("dense_1")

        with tf.GradientTape() as tape:
            conv_out = conv_model(img_array)
            tape.watch(conv_out)
            pooled = gap(conv_out)
            logits = dense(pooled)                # shape (1, 8)
            # Pick the class with highest *sigmoid* probability
            top_idx = tf.argmax(logits[0])
            top_score = logits[:, top_idx]

        grads = tape.gradient(top_score, conv_out)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_out = conv_out[0]                     # remove batch dim
        heatmap = conv_out @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0)
        if tf.math.reduce_max(heatmap) > 0:
            heatmap /= tf.math.reduce_max(heatmap)
        return heatmap.numpy()
    except Exception as e:
        st.error(f"Grad-CAM error: {e}")
        return np.zeros((7, 7))

# --------------------- PRE-PROCESS -----------------------
def preprocess_image(pil_img):
    img = np.array(pil_img)
    if img.ndim == 2:                                   # grayscale → RGB
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:                               # RGBA → RGB
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    resized = cv2.resize(img, (224, 224))
    arr = resized.astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr, resized

# ----------------------- UI -----------------------------
st.write("Upload a **fundus** image → get **multi-label** diagnosis + **Grad-CAM** explanation.")

uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "tiff"])

if uploaded and model:
    img_pil = Image.open(uploaded).convert("RGB")
    img_array, img_resized = preprocess_image(img_pil)

    # ---- prediction ----
    with st.spinner("Predicting…"):
        logits = model.predict(img_array, verbose=0)[0]      # sigmoid logits
        probs = 1 / (1 + np.exp(-logits))                  # manual sigmoid (just in case)

    # ---- Grad-CAM ----
    with st.spinner("Building Grad-CAM…"):
        heatmap = make_gradcam_heatmap(img_array, model)
        hm_resized = cv2.resize(heatmap, (224, 224))
        hm_resized = np.uint8(255 * hm_resized)
        hm_colored = cv2.applyColorMap(hm_resized, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_resized, 0.6, hm_colored, 0.4, 0)

    # ---- display ----
    c1, c2 = st.columns(2)
    with c1:
        st.header("Original")
        st.image(img_pil, use_container_width=True)
    with c2:
        st.header("Grad-CAM (red = high attention)")
        st.image(overlay, use_container_width=True)

    # ---- results table + threshold slider ----
    st.header("Diagnosis (multi-label)")
    threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.5, 0.05)

    rows = []
    top_idx = np.argmax(probs)
    for i, cls in enumerate(CLASS_NAMES):
        p = probs[i]
        detected = "Yes" if p >= threshold else "No"
        top_mark = " (most likely)" if i == top_idx else ""
        rows.append([f"{cls} - {CLASS_LABELS[cls]}{top_mark}",
                     f"{p*100:5.2f}%", detected])

    df = pd.DataFrame(rows, columns=["Disease", "Confidence", f"Detected ≥ {threshold:.0%}"])
    st.table(df)

    # highlight the class with the highest probability
    top_cls = CLASS_NAMES[top_idx]
    st.success(f"**Highest probability: {CLASS_LABELS[top_cls]} – {probs[top_idx]*100:.2f}%**")

    # -------------------------------------------------
    st.info("""
    **Interpretation**
    - **Red / yellow** in Grad-CAM → region the model used for the *most confident* class.
    - Each disease is evaluated **independently** (sigmoid).  
      Lowering the threshold will show more “possible” findings.
    """)

elif uploaded and not model:
    st.error("Model failed to load – check the file path.")
else:
    st.info("↑ Upload a retinal image to start.")