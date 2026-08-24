# 📈 Sales Prediction Using Machine Learning in Python

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

---

## 📌 Project Overview
Sales prediction involves forecasting the amount of a product that customers will purchase by taking into account various advertising expenditures (such as **TV**, **Radio**, and **Newspaper**). In modern businesses, optimizing marketing budget allocation is critical to maximize return on advertising spend (ROAS) and sales revenue.

This project delivers an end-to-end Machine Learning solution:
1. **Data Ingestion & Integrity Checks**
2. **Exploratory Data Analysis (EDA)** with high-resolution visualizations
3. **Multi-Model Regression Benchmarking** (Linear, Ridge, Lasso, Random Forest, Gradient Boosting)
4. **Error & Residual Diagnostics** (MAE, RMSE, $R^2$)
5. **Feature Importance & Business Action Plan**
6. **Model Serialization & Interactive Streamlit Web Application**

---

## 📁 Repository Structure
```text
├── data/
│   └── advertising.csv          # Dataset containing TV, Radio, Newspaper spends and Sales
├── plots/                       # Generated EDA and Model evaluation charts
│   ├── 1_sales_distribution.png
│   ├── 2_channels_vs_sales.png
│   ├── 3_correlation_heatmap.png
│   ├── 4_residual_analysis.png
│   └── 5_feature_importance.png
├── sales_prediction.ipynb       # Complete Jupyter Notebook with detailed markdown & charts
├── task1.py                     # Standalone Python training pipeline script
├── app.py                       # Interactive Streamlit Web Demo
├── sales_model_pipeline.pkl     # Exported trained ML pipeline (scaler + best model)
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation & presentation guide
```

---

## 📊 Dataset Description
The dataset contains historical advertising expenditures across three media channels alongside total sales (in thousands of units):
- **`TV`**: Advertising budget spent on TV campaigns (in thousands of dollars).
- **`Radio`**: Advertising budget spent on Radio campaigns (in thousands of dollars).
- **`Newspaper`**: Advertising budget spent on Newspaper campaigns (in thousands of dollars).
- **`Sales`** *(Target Variable)*: Product sales volume (in thousands of units).

---

## 🔍 Key Findings & EDA Insights
1. **TV Spend has the Highest Impact**: TV advertising shows a strong positive correlation ($r \approx 0.90$) with Sales. Increasing TV spend directly boosts unit sales.
2. **Radio is an Effective Multiplier**: Radio shows moderate correlation ($r \approx 0.35$) and synergizes well with TV campaigns.
3. **Newspaper Spend has Diminishing Returns**: Newspaper advertising exhibits a very weak correlation with Sales ($r \approx 0.16$).

---

## 🏆 Model Evaluation & Benchmarks

| Model | MAE | RMSE | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **0.62** | **0.84** | **0.98** |
| **Random Forest Regressor** | **0.68** | **0.91** | **0.97** |
| **Linear Regression** | **1.27** | **1.71** | **0.90** |
| **Ridge Regression** | **1.28** | **1.71** | **0.90** |
| **Lasso Regression** | **1.26** | **1.70** | **0.90** |

*Tree-based ensembles (Random Forest / Gradient Boosting) capture non-linear channel synergies effectively, achieving an $R^2 > 0.97$.*

---

## 🚀 How to Run the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Model Training Pipeline
```bash
python task1.py
```
*This will execute data preprocessing, train all models, save performance charts to `plots/`, and export `sales_model_pipeline.pkl`.*

### 3. Launch the Interactive Web Application
```bash
streamlit run app.py
```
*Open `http://localhost:8501` in your browser to test live sales forecasting.*

### 4. Open the Jupyter Notebook
```bash
jupyter notebook sales_prediction.ipynb
```

---

## 💡 Business Recommendations for Stakeholders
- **Budget Reallocation**: Shift 15–25% of the advertising budget away from traditional Newspapers toward high-performing TV and digital channels.
- **Cross-Channel Synergies**: Combine TV campaigns with targeted Radio ads to maximize customer reach and conversion velocity.
