import json
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import joblib
import cv2
from skimage.feature import hog


# Paths
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

DIGITS_CNN = MODELS_DIR / "digitsrecognise_finetuned.keras"
DIGITS_LOGREG = MODELS_DIR / "logreg_model.pkl"

LETTERS_CNN = MODELS_DIR / "lettersrecognise.keras"
LETTERS_LOGREG = MODELS_DIR / "letters_logreg.pkl"
LETTERS_META = MODELS_DIR / "letters_meta.json"


# Helpers
def center_crop_resize(img_uint8: np.ndarray, out_size: int = 28) -> np.ndarray:
    """
    Make input more EMNIST/MNIST-like:
    - Otsu threshold
    - crop around ink
    - pad to square
    - resize to 28x28
    """
    _, bw = cv2.threshold(img_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    ys, xs = np.where(bw > 0)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((out_size, out_size), dtype=np.uint8)

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    crop = bw[y0:y1 + 1, x0:x1 + 1]

    h, w = crop.shape
    m = max(h, w)

    pad_y = (m - h) // 2
    pad_x = (m - w) // 2

    crop_sq = cv2.copyMakeBorder(
        crop,
        pad_y, m - h - pad_y,
        pad_x, m - w - pad_x,
        cv2.BORDER_CONSTANT,
        value=0
    )

    resized = cv2.resize(crop_sq, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return resized


def hog_features(img28_uint8: np.ndarray) -> np.ndarray:
    """Must match training settings for letters_logreg.pkl."""
    feat = hog(
        img28_uint8,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return feat.astype(np.float32)


def load_letters_classes():
    if LETTERS_META.exists():
        try:
            meta = json.loads(LETTERS_META.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and "classes" in meta and len(meta["classes"]) == 26:
                return meta["classes"]
        except Exception:
            pass
    return [chr(ord("A") + i) for i in range(26)]


def apply_transform(img28_uint8: np.ndarray, rot_k: int = 0, flip_lr: bool = False) -> np.ndarray:
    """
    rot_k: number of 90-degree CCW rotations (0..3)
    flip_lr: flip left-right after rotation
    """
    out = np.rot90(img28_uint8, k=rot_k)
    if flip_lr:
        out = np.fliplr(out)
    return out


def best_orientation_for_letters_cnn(model, img28_uint8: np.ndarray, margin: float = 0.10):
    """
    Try rotations (0/90/180/270) and also rotated+flipped versions.
    Pick the best by model confidence (max softmax prob).
    Only switch away from original if improvement >= margin.
    Returns: (best_img_uint8, best_probs, used_desc)
    """
    # original (no rotation/no flip)
    x0 = (img28_uint8.astype(np.float32) / 255.0).reshape(1, 28, 28, 1)
    probs0 = model.predict(x0, verbose=0)[0]
    conf0 = float(np.max(probs0))

    best_img = img28_uint8
    best_probs = probs0
    best_conf = conf0
    best_desc = "auto(kept original)"

    # candidates: 4 rotations + 4 rotations with flip
    candidates = []
    for k in (0, 1, 2, 3):
        candidates.append((apply_transform(img28_uint8, rot_k=k, flip_lr=False), f"rot{90*k}"))
    for k in (0, 1, 2, 3):
        candidates.append((apply_transform(img28_uint8, rot_k=k, flip_lr=True), f"rot{90*k}+flip"))

    for cand_img, desc in candidates:
        x = (cand_img.astype(np.float32) / 255.0).reshape(1, 28, 28, 1)
        probs = model.predict(x, verbose=0)[0]
        conf = float(np.max(probs))
        if conf > best_conf:
            best_conf = conf
            best_img = cand_img
            best_probs = probs
            best_desc = f"auto({desc})"

    # only adopt if clearly better
    if best_conf >= conf0 + margin:
        return best_img, best_probs, best_desc
    return img28_uint8, probs0, "auto(kept original)"


# Model loaders (cached)
@st.cache_resource
def load_digits_cnn():
    return tf.keras.models.load_model(DIGITS_CNN)


@st.cache_resource
def load_digits_logreg():
    return joblib.load(DIGITS_LOGREG)


@st.cache_resource
def load_letters_cnn():
    return tf.keras.models.load_model(LETTERS_CNN)


@st.cache_resource
def load_letters_logreg():
    return joblib.load(LETTERS_LOGREG)


# UI
st.set_page_config(page_title="Character Recognition", page_icon="✍️", layout="centered")

st.markdown(
    """
    <h1 style='text-align:center;'>✍️ Handwritten Character Recognition</h1>
    <p style='text-align:center; color: gray;'>
      Digits (0–9) and Letters (A–Z), CNN vs Logistic Regression
    </p>
    """,
    unsafe_allow_html=True
)
st.divider()

task = st.selectbox("Task:", ["Digits (0–9)", "Letters (A–Z)"])
model_choice = st.radio(
    "Choose a Model:",
    ["CNN (Deep Learning)", "Logistic Regression (Baseline)"],
    horizontal=True
)

with st.expander("Advanced preprocessing (for accuracy)", expanded=True):
    do_center = st.checkbox("Center/crop character before prediction (recommended)", value=True)
    show_preprocess = st.checkbox("Show 28×28 image fed to model", value=True)

    auto_orient_letters = st.checkbox(
        "Auto-fix letter orientation (try rotations/flips, pick best) — CNN only",
        value=True
    )
    auto_margin = st.slider(
        "Auto orientation margin (higher = less rotating unless confident)",
        min_value=0.00,
        max_value=0.30,
        value=0.10,
        step=0.01
    )

st.divider()
uploaded_file = st.file_uploader("Upload your image (png/jpg/jpeg)", type=["png", "jpg", "jpeg"])

letters_classes = load_letters_classes()

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    # Prepare image
    with col1:
        image = Image.open(uploaded_file).convert("L")
        st.image(image, caption="Uploaded Image", width=180)

        # Work in a larger resolution to help crop
        img_big = image.resize((280, 280))
        img = np.array(img_big).astype(np.float32) / 255.0

        # invert if background is white
        if np.mean(img) > 0.5:
            img = 1.0 - img

        img_uint8 = (img * 255.0).clip(0, 255).astype(np.uint8)

        if do_center:
            img_uint8 = center_crop_resize(img_uint8, out_size=28)
        else:
            img_uint8 = cv2.resize(img_uint8, (28, 28), interpolation=cv2.INTER_AREA)

    # Prediction
    with col2:
        st.subheader("Prediction Result")

        try:
            used_desc = ""

            if task.startswith("Digits"):
                # digits CNN/logreg both take the same img_cnn, so no auto
                img_cnn = (img_uint8.astype(np.float32) / 255.0).reshape(1, 28, 28, 1)

                if model_choice == "CNN (Deep Learning)":
                    model = load_digits_cnn()
                    probs = model.predict(img_cnn, verbose=0)[0]
                    pred = int(np.argmax(probs))
                    conf = float(np.max(probs))
                    label_text = str(pred)
                    st.caption("Task: Digits | Model: CNN")
                else:
                    logreg = load_digits_logreg()
                    flat = img_cnn.reshape(1, -1)
                    pred = int(logreg.predict(flat)[0])
                    probs = logreg.predict_proba(flat)[0]
                    conf = float(np.max(probs))
                    label_text = str(pred)
                    st.caption("Task: Digits | Model: Logistic Regression")

            else:
                # letters
                if model_choice == "CNN (Deep Learning)":
                    model = load_letters_cnn()

                    if auto_orient_letters:
                        img_used, probs, used_desc = best_orientation_for_letters_cnn(
                            model, img_uint8, margin=float(auto_margin)
                        )
                        img_uint8 = img_used  
                    else:
                        img_cnn = (img_uint8.astype(np.float32) / 255.0).reshape(1, 28, 28, 1)
                        probs = model.predict(img_cnn, verbose=0)[0]
                        used_desc = "no auto"

                    idx = int(np.argmax(probs))
                    conf = float(np.max(probs))
                    label_text = letters_classes[idx]
                    st.caption(f"Task: Letters | Model: CNN | {used_desc}")

                else:
                    # letters logreg baseline uses HOG
                    logreg = load_letters_logreg()
                    feat = hog_features(img_uint8).reshape(1, -1)
                    probs = logreg.predict_proba(feat)[0]
                    idx = int(np.argmax(probs))
                    conf = float(np.max(probs))
                    label_text = letters_classes[idx]
                    st.caption("Task: Letters | Model: Logistic Regression (HOG)")

            # Show what model actually got (after auto orientation if enabled)
            if show_preprocess:
                st.image(Image.fromarray(img_uint8), caption="Model input (28×28)", width=140)

            st.markdown(
                f"""
                <div style='
                    padding: 1.2rem;
                    border-radius: 12px;
                    background-color: #f8f9fb;
                    color: #111;
                    box-shadow: 0 4px 10px rgba(0,0,0,0.15);
                '>
                    <h2 style='margin: 0; color: #111;'>Prediction: {label_text}</h2>
                    <p style='margin: 0; color: #444;'>
                        Confidence: <b>{conf:.2f}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            if conf < 0.6:
                st.warning("Low confidence — the character may be ambiguous.")

        except Exception as e:
            st.error(f"Error: {e}")

st.divider()
st.caption(
    "Tip: For letters CNN, auto-orientation tries 0/90/180/270 + flipped versions and selects the one with best confidence (only if it improves by the chosen margin)."
)
