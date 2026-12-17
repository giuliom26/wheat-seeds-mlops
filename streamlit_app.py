"""
Web app (Streamlit version) for the cloud deployment.
Users type the 7 seed measurements and get the predicted wheat variety.

Run locally:  streamlit run streamlit_app.py   (opens http://localhost:8501)
Deployed on Streamlit Community Cloud straight from the GitHub repo.
"""
import os

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

CLASSES = ["Kama", "Rosa", "Canadian"]
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "seeds_model.keras")


@st.cache_resource  # load the model once, not on every click
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()

st.title("🌾 Wheat Seed Classifier")
st.write("Enter the measurements of a wheat kernel to predict its variety "
         "(**Kama**, **Rosa** or **Canadian**). Model: Keras neural network, tracked with MLflow.")

EXAMPLES = {
    "Kama example":     [15.26, 14.84, 0.871, 5.763, 3.312, 2.221, 5.22],
    "Rosa example":     [17.63, 15.98, 0.8673, 6.191, 3.561, 4.076, 6.06],
    "Canadian example": [11.84, 13.21, 0.8521, 5.175, 2.836, 3.598, 5.044],
}
example = st.selectbox("Start from an example (then change any value):", list(EXAMPLES))
v = EXAMPLES[example]

col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Area", value=v[0], format="%.4f")
    perimeter = st.number_input("Perimeter", value=v[1], format="%.4f")
    compactness = st.number_input("Compactness", value=v[2], format="%.4f")
    kernel_length = st.number_input("Kernel length", value=v[3], format="%.4f")
with col2:
    kernel_width = st.number_input("Kernel width", value=v[4], format="%.4f")
    asymmetry = st.number_input("Asymmetry coefficient", value=v[5], format="%.4f")
    groove_length = st.number_input("Kernel groove length", value=v[6], format="%.4f")

if st.button("Predict", type="primary"):
    x = np.array([[area, perimeter, compactness, kernel_length,
                   kernel_width, asymmetry, groove_length]], dtype="float32")
    probs = model.predict(x, verbose=0)[0]
    best = int(np.argmax(probs))
    st.success(f"Predicted variety: **{CLASSES[best]}** ({probs[best]:.0%} confidence)")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=CLASSES))
