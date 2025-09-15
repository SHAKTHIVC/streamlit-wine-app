# wine_app.py
import streamlit as st
import numpy as np
import pickle
from sklearn.datasets import load_wine

# Load Wine dataset for target names
wine = load_wine()

# Load trained pipeline
with open('wine_pipeline.pkl', 'rb') as f:
    pipeline = pickle.load(f)

# ----------------------
# PAGE CONFIG
# ----------------------
st.set_page_config(
    page_title="Wine Classifier 🍷",
    page_icon="🍇",
    layout="wide",
)

# ----------------------
# DARK THEME STYLING
# ----------------------
st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    h1, h2, h3, h4 {
        color: #ffd700;
    }
    .stButton>button {
        background-color: #ff7f50;
        color: white;
        border-radius: 12px;
        height: 3em;
        width: 100%;
        font-size: 18px;
    }
    .stNumberInput>div>input {
        background-color: #1e1e1e;
        color: #ffffff;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------
# HEADER
# ----------------------
st.title("🍷 Wine Classifier")
st.write("Enter the 13 chemical properties to predict the Wine class.")

# ----------------------
# INPUTS (organized in 3 columns)
# ----------------------
cols = st.columns(3)
features = wine.feature_names
inputs = []

for i, feature in enumerate(features):
    with cols[i % 3]:
        val = st.number_input(feature, min_value=0.0, max_value=50.0, value=0.5)
        inputs.append(val)

# ----------------------
# PREDICTION
# ----------------------
if st.button("Predict"):
    data = np.array([inputs])
    pred_class = pipeline.predict(data)[0]
    pred_prob  = pipeline.predict_proba(data).max()
    
    st.markdown(
        f"<h3 style='color:#00ff00'>Predicted Class: {wine.target_names[pred_class]}</h3>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<h4 style='color:#00ffff'>Prediction Probability: {pred_prob:.2f}</h4>",
        unsafe_allow_html=True
    )
