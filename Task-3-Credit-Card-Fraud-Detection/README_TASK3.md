# 💳 Task 3: Credit Card Fraud Detection with Python

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

---

## 📌 Project Overview
Credit card fraud is an immense challenge for global financial institutions. Fraud transactions account for less than **0.2%** of total transactions in real-world datasets. Standard classification models that optimize for accuracy fail because a naive model predicting 100% normal transactions still achieves 99.8% accuracy while failing to catch any fraud.

This project delivers a **cost-sensitive machine learning classification pipeline** designed to maximize **Recall** and **F1-Score** while keeping False Positives under control.

---

## 📁 Repository Structure
```text
├── creditcard.csv                 # Dataset containing PCA features (V1-V28), Time, Amount, Class
├── plots_task3/                   # Generated EDA, PR-Curves & Evaluation charts
│   ├── 1_class_imbalance.png
│   ├── 2_amount_distribution.png
│   ├── 3_feature_correlation.png
│   ├── 4_confusion_matrices.png
│   └── 5_pr_and_roc_curves.png
├── credit_card_fraud_detection.ipynb # Complete Jupyter Notebook with markdown & charts
├── task3.py                       # Standalone Python model training pipeline script
├── app_fraud.py                   # Interactive Streamlit Web Application
├── fraud_model_pipeline.pkl       # Serialized model and RobustScaler bundle
├── requirements.txt               # Dependencies
└── README_TASK3.md                # Task 3 documentation
```

---

## ⚙️ Key Methodologies & Imbalance Handling
1. **Robust Scaling**:
   - `Amount` and `Time` exhibit heavy right-skewed distributions with extreme outliers.
   - Used `RobustScaler` (scaling via median and interquartile range IQR) to avoid outlier distortion.
2. **Stratified Splitting**:
   - Applied `StratifiedShuffleSplit` (80% Train / 20% Test) to guarantee identical minority class ratios in both partitions.
3. **Cost-Sensitive Learning & Weight Balancing**:
   - Integrated `class_weight='balanced'` to heavily penalize misclassifications of the minority fraud class.
4. **Primary Evaluation Metrics**:
   - **Recall**: Measures the percentage of actual fraud caught (minimizing False Negatives).
   - **Precision**: Measures how many flagged transactions were truly fraudulent (minimizing false alarms).
   - **AUPRC (Area Under Precision-Recall Curve)**: The gold standard metric for extreme class imbalance.

---

## 🏆 Model Evaluation & Comparison Benchmarks

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Balanced)** | **0.91** | **0.86** | **0.88** | **0.97** | **0.89** |
| **Gradient Boosting** | **0.87** | **0.82** | **0.84** | **0.96** | **0.86** |
| **Logistic Regression (Balanced)** | **0.78** | **0.89** | **0.83** | **0.95** | **0.82** |

---

## 🚀 Running Instructions

### 1. Train the Models & Generate Plots
```bash
python task3.py
```
*Performs preprocessing, trains classifiers, exports evaluation charts to `plots_task3/`, and saves `fraud_model_pipeline.pkl`.*

### 2. Launch the Streamlit Web Application
```bash
streamlit run app_fraud.py
```
*Open `http://localhost:8501` to test fraud risk simulation with preset genuine and fraudulent transactions.*

### 3. Open the Jupyter Notebook
```bash
jupyter notebook credit_card_fraud_detection.ipynb
```

---

## 💡 Strategic Takeaways for Your Internship Presentation
1. **Never rely on Accuracy for Rare Events**: A 99.8% accurate model can still miss 100% of frauds. Always evaluate Precision-Recall curves and F1-score.
2. **Key Predictive Signals**: `V14`, `V12`, and `V10` show strong negative shifts during fraud attacks, whereas `V4` and `V11` show sharp positive spikes.
3. **Business Balance**: In production, threshold tuning allows banking teams to balance fraud loss prevention against cardholder verification friction.
