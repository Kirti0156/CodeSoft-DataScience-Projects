import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="💳",
    layout="wide"
)

# Header
st.title("💳 Credit Card Fraud Detection AI System")
st.markdown("""
Real-time transaction risk scoring and anomaly detection using **Cost-Sensitive Machine Learning**.
""")

# Load saved pipeline
PIPELINE_PATH = "fraud_model_pipeline.pkl"

if not os.path.exists(PIPELINE_PATH):
    st.warning("⚠️ Trained model pipeline not found. Please run `python task3.py` in your terminal to train and save the model first.")
    st.stop()

pipeline = joblib.load(PIPELINE_PATH)
model = pipeline['model']
scaler_amount = pipeline['scaler_amount']
scaler_time = pipeline['scaler_time']
feature_names = pipeline['feature_names']
model_name = pipeline.get('model_name', 'Trained Classifier')

# Sidebar
st.sidebar.header("📌 System Details")
st.sidebar.info(
    f"""
    **Task:** Credit Card Fraud Classification
    **Model:** {model_name}
    **Challenge:** Extreme Imbalance (~0.17% fraud rate)
    """
)
st.sidebar.markdown("---")
st.sidebar.subheader("💡 Key Risk Indicators")
st.sidebar.markdown(
    """
    - **`V14`, `V12`, `V10`**: Strong negative correlations with fraud (sharp drops indicate high fraud risk).
    - **`V4`, `V11`**: Strong positive correlations with fraud.
    - **Amount Outliers**: Extreme deviations combined with anomalous PCA signatures.
    """
)

# Quick Preset Buttons
st.subheader("⚡ Quick Simulation Presets")
preset_col1, preset_col2 = st.columns([1, 1])

preset_type = "custom"
if preset_col1.button("🟢 Load Typical Genuine Transaction", use_container_width=True):
    preset_type = "normal"
if preset_col2.button("🔴 Load High-Risk Suspicious Transaction", use_container_width=True):
    preset_type = "fraud"

# Two Column Form
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📝 Transaction Parameters")
    
    if preset_type == "normal":
        def_amt = 45.50
        def_time = 3600.0
        def_v4 = 0.1
        def_v10 = 0.05
        def_v12 = -0.1
        def_v14 = 0.02
        def_v17 = 0.1
    elif preset_type == "fraud":
        def_amt = 750.00
        def_time = 14200.0
        def_v4 = 4.2
        def_v10 = -4.8
        def_v12 = -5.1
        def_v14 = -6.5
        def_v17 = -3.8
    else:
        def_amt = 85.00
        def_time = 7200.0
        def_v4 = 0.0
        def_v10 = 0.0
        def_v12 = 0.0
        def_v14 = 0.0
        def_v17 = 0.0

    amount = st.number_input("Transaction Amount ($ USD)", min_value=0.01, max_value=50000.0, value=def_amt, step=5.0)
    time_val = st.number_input("Time Elapsed (seconds)", min_value=0.0, max_value=200000.0, value=def_time, step=100.0)
    
    st.markdown("##### 🔬 Critical Anonymized PCA Features:")
    v14 = st.slider("V14 (Primary Fraud Indicator)", min_value=-15.0, max_value=5.0, value=def_v14, step=0.1)
    v12 = st.slider("V12 (Secondary Fraud Indicator)", min_value=-15.0, max_value=5.0, value=def_v12, step=0.1)
    v10 = st.slider("V10", min_value=-15.0, max_value=5.0, value=def_v10, step=0.1)
    v4  = st.slider("V4 (Anomaly Indicator)", min_value=-5.0, max_value=15.0, value=def_v4, step=0.1)
    v17 = st.slider("V17", min_value=-15.0, max_value=5.0, value=def_v17, step=0.1)

with col2:
    st.subheader("🛡️ Real-Time Security Evaluation")
    
    # Construct complete input vector
    input_dict = {feat: 0.0 for feat in feature_names}
    input_dict['V14'] = v14
    input_dict['V12'] = v12
    input_dict['V10'] = v10
    input_dict['V4'] = v4
    input_dict['V17'] = v17
    
    # Scale Amount and Time
    scaled_amt = scaler_amount.transform([[amount]])[0, 0]
    scaled_tm = scaler_time.transform([[time_val]])[0, 0]
    input_dict['Scaled_Amount'] = scaled_amt
    input_dict['Scaled_Time'] = scaled_tm
    
    input_df = pd.DataFrame([input_dict])[feature_names]
    
    # Predict
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0, 1] if hasattr(model, 'predict_proba') else (1.0 if pred == 1 else 0.0)
    
    risk_percentage = prob * 100
    
    if pred == 1 or risk_percentage >= 50.0:
        st.markdown(f"""
        <div style="background-color: #ffebee; border: 2px solid #e53935; border-radius: 12px; padding: 20px; text-align: center;">
            <h2 style="color: #c62828; margin: 0;">🚨 HIGH FRAUD RISK DETECTED</h2>
            <h1 style="color: #b71c1c; font-size: 3rem; margin: 10px 0;">{risk_percentage:.1f}% Risk Score</h1>
            <p style="color: #424242; font-size: 1.1rem; margin: 0;"><b>Action:</b> Transaction Flagged & Blocked for Verification.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background-color: #e8f5e9; border: 2px solid #43a047; border-radius: 12px; padding: 20px; text-align: center;">
            <h2 style="color: #2e7d32; margin: 0;">✅ TRANSACTION APPROVED</h2>
            <h1 style="color: #1b5e20; font-size: 3rem; margin: 10px 0;">{risk_percentage:.1f}% Risk Score</h1>
            <p style="color: #424242; font-size: 1.1rem; margin: 0;"><b>Status:</b> Transaction verified as genuine.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("#### 🔍 Transaction Summary")
    summary_df = pd.DataFrame({
        "Parameter": ["Amount", "Estimated Time", "V14 Level", "V12 Level", "V4 Level"],
        "Value": [f"${amount:,.2f}", f"{time_val:,.0f}s", f"{v14:.2f}", f"{v12:.2f}", f"{v4:.2f}"]
    })
    st.table(summary_df)

st.markdown("---")
st.caption("Data Science Internship Task 3 — Credit Card Fraud Detection using Cost-Sensitive Machine Learning.")
