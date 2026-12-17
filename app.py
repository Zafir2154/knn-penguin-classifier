import os

import joblib
import numpy as np
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "knn_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

st.set_page_config(
    page_title="Penguin Species Classifier",
    page_icon="🐧",
    layout="centered",
)

st.title("🐧 Penguin Species Classifier")
st.write("Enter the penguin's measurements to predict its species.")

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    st.error("Model files not found. Run `python train.py` first.")
    st.stop()

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

model, scaler = load_artifacts()

st.subheader("Penguin Measurements")

bill_length = st.number_input(
    "Bill Length (mm)", min_value=0.0, value=45.0, step=0.1
)
bill_depth = st.number_input(
    "Bill Depth (mm)", min_value=0.0, value=17.0, step=0.1
)
flipper_length = st.number_input(
    "Flipper Length (mm)", min_value=0.0, value=200.0, step=1.0
)
body_mass = st.number_input(
    "Body Mass (g)", min_value=0.0, value=4000.0, step=10.0
)

if st.button("Predict Species", type="primary"):
    input_data = np.array([[
        bill_length,
        bill_depth,
        flipper_length,
        body_mass,
    ]])

    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)[0]

    st.success(f"Predicted Penguin Species: **{prediction}**")
