import streamlit as st
import tensorflow as tf
import json
import numpy as np
from PIL import Image
import os

st.set_page_config(page_title="Skin Health Analyzer", page_icon="🩺")

MODEL_PATH = r"C:\Swati\githubprojects\Skin\models\skin_model.h5"
LABELS_PATH = r"C:\Swati\githubprojects\Skin\models\class_indices.json"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource
def load_labels():
    with open(LABELS_PATH, "r") as f:
        class_indices = json.load(f)
    # reverse: idx -> label
    return {v: k for k, v in class_indices.items()}

model = load_model()
idx_to_class = load_labels()

st.title("🩺 AI Skin Health Analyzer")
st.write("Upload a skin lesion image. This is **not medical advice** — use for learning/demo only.")

uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if uploaded is not None:

    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img_resized = img.resize((224, 224))
    arr = np.array(img_resized) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr)
    pred_idx = int(np.argmax(preds))
    pred_label = idx_to_class.get(pred_idx, "unknown")
    confidence = float(np.max(preds)) * 100

    st.subheader(f"Prediction: **{pred_label}**")
    st.write(f"Confidence: `{confidence:.1f}%`")

    st.info("If this is for real patients, always show to a dermatologist.")
else:
    st.write("⬆️ Upload a JPG/PNG to analyze.")
