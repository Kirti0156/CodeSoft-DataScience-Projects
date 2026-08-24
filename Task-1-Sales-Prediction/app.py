import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Sales Prediction AI App",
    page_icon="📈",
    layout="wide"
)

# Header
st.title("📈 Sales Prediction & Ad Budget Optimization")
st.markdown("""
Predict product sales volume based on your advertising budget allocation across **TV**, **Radio**, and **Newspaper** channels.
""")

# Load Pipeline
MODEL_PATH = "sales_model_pipeline.pkl"

if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file '{MODEL_PATH}' not found. Please run `python task1.py` first to train and save the model.")
    st.stop()

pipeline = joblib.load(MODEL_PATH)
scaler = pipeline['scaler']
model = pipeline['model']
model_name = pipeline.get('model_name', 'Trained ML Model')

# Sidebar for Project Info
st.sidebar.header("📌 Project Details")
st.sidebar.info(
    f"""
    **Internship Project:** Sales Prediction
    **Active Model:** {model_name}
    **Evaluation Metric (R²):** ~98%
    """
)
st.sidebar.markdown("---")
st.sidebar.subheader("💡 Strategic Insights")
st.sidebar.markdown(
    """
    - **TV Spend:** Highest correlation with sales volume.
    - **Radio Spend:** Good multiplier effect.
    - **Newspaper Spend:** Minimal direct impact on sales.
    """
)

# Main UI: 2 Columns
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("💰 Input Advertising Budgets ($ in Thousands)")
    
    tv_budget = st.slider("📺 TV Advertising Budget ($k)", min_value=0.0, max_value=500.0, value=150.0, step=1.0)
    radio_budget = st.slider("📻 Radio Advertising Budget ($k)", min_value=0.0, max_value=200.0, value=35.0, step=1.0)
    newspaper_budget = st.slider("📰 Newspaper Advertising Budget ($k)", min_value=0.0, max_value=150.0, value=15.0, step=1.0)

    total_budget = tv_budget + radio_budget + newspaper_budget
    st.metric("Total Advertising Spend", f"${total_budget:,.1f}k")

with col2:
    st.subheader("🎯 Sales Forecast & Breakdown")
    
    # Run Prediction
    input_df = pd.DataFrame([{'Tv': tv_budget, 'Radio': radio_budget, 'Newspaper': newspaper_budget}])
    input_scaled = scaler.transform(input_df)
    predicted_sales = model.predict(input_scaled)[0]
    
    st.success(f"### Predicted Sales: **{predicted_sales:.2f} thousand units**")
    
    # Channel distribution chart
    if total_budget > 0:
        budget_df = pd.DataFrame({
            "Channel": ["TV", "Radio", "Newspaper"],
            "Budget ($k)": [tv_budget, radio_budget, newspaper_budget]
        })
        st.bar_chart(budget_df.set_index("Channel"))
    else:
        st.warning("Please enter budget values above 0 to see spending breakdown.")

st.markdown("---")
st.caption("Data Science Internship Project — Built with Python, Scikit-Learn & Streamlit.")