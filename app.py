import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import joblib

st.set_page_config(
    page_title="Digits Recognition", page_icon="0",layout="centered"
)



def trained_model():
    return tf.keras.models.load_model("digitsrecognise_finetuned.keras")
def load_logreg():
    return joblib.load("logreg_model.pkl")

model = trained_model()
logreg_model = load_logreg()

st.markdown("""<h1 style='text-align: center;'>✍️ Handwritten Digit Recognition</h1>
    <p style='text-align: center; color: gray;'>
    Upload a handwritten digit (0–9) and choose a model to predict it
    </p>""",     unsafe_allow_html=True
)
st.divider()

st.subheader("Model Selection")

model_choice = st.radio("Choose a Model:", ["CNN (Deep Learning)", "Logistic Regression (Baseline)"], horizontal=True)
st.divider()
st.subheader("Upload Image")

uploaded_file = st.file_uploader(
    "Upload your image", type=["png","jpg","jpeg"]
)

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    #Image column
    with col1:
        image = Image.open(uploaded_file).convert("L")
        st.image(image, caption="Uploaded Image", width=180)

        img = image.resize((28, 28))
        img = np.array(img).astype("float32") / 255.0

        if np.mean(img) > 0.5:
            img = 1.0 - img

        img = img.reshape(1, 28, 28, 1)

    #Result column
    with col2:
        st.subheader("Prediction Result")

        if model_choice == "CNN (Deep Learning)":
            preds = model.predict(img)
            predicted_digit = int(np.argmax(preds))
            confidence = float(np.max(preds))
            st.caption("Model: Convolutional Neural Network")

        else:
            img_flat = img.reshape(1, -1)
            predicted_digit = int(logreg_model.predict(img_flat)[0])
            probs = logreg_model.predict_proba(img_flat)
            confidence = float(np.max(probs))
            st.caption("Model: Logistic Regression")

        st.markdown(
             f"""
            <div style='
                padding: 1.2rem;
                border-radius: 12px;
                background-color: #f8f9fb;
                color: #111;
                box-shadow: 0 4px 10px rgba(0,0,0,0.15);
            '>
                <h2 style='margin: 0; color: #111;'>Digit: {predicted_digit}</h2>
                <p style='margin: 0; color: #444;'>
                    Confidence: <b>{confidence:.2f}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True

        )

        if confidence < 0.6:
            st.warning("Low confidence — the digit may be ambiguous.")

st.divider()

# Footer
st.caption(
    "This system compares a deep learning CNN with a traditional Logistic Regression model."
)