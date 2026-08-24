"""
Sales Prediction Using Machine Learning
Data Science Internship Project

This script performs end-to-end Sales Prediction:
1. Data loading & cleaning
2. Exploratory Data Analysis (saves charts to 'plots/' directory)
3. Multi-model regression training (Linear, Ridge, Lasso, Random Forest, Gradient Boosting)
4. Evaluation with MAE, RMSE, R² metrics
5. Model persistence (sales_model_pipeline.pkl)
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to save plots without blocking
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create directory for saving visualizations
os.makedirs('plots', exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

print("=" * 60)
print("  SALES PREDICTION USING PYTHON - MACHINE LEARNING PIPELINE")
print("=" * 60)

# ----------------------------------------------------
# 1. DATA INGESTION & INSPECTION
# ----------------------------------------------------
csv_path = 'advertising.csv'
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"'{csv_path}' not found. Please ensure the dataset is in the working directory.")

df = pd.read_csv(csv_path)
print(f"\n[1/7] Data Loaded Successfully. Shape: {df.shape[0]} rows, {df.shape[1]} columns")

# Drop redundant index column if present
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

df.columns = df.columns.str.strip().str.capitalize()
print(f"Columns: {list(df.columns)}")

print("\n--- Summary Statistics ---")
print(df.describe().round(2))

# ----------------------------------------------------
# 2. DATA INTEGRITY & CLEANING
# ----------------------------------------------------
missing_count = df.isnull().sum().sum()
duplicate_count = df.duplicated().sum()
print(f"\n[2/7] Integrity Checks: {missing_count} missing values, {duplicate_count} duplicates found.")

# ----------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ----------------------------------------------------
print("\n[3/7] Generating EDA Visualizations...")

# A. Target Distribution
plt.figure(figsize=(8, 4))
sns.histplot(df['Sales'], kde=True, color='teal', bins=20)
plt.title('Distribution of Sales (Target Variable)', fontsize=13, fontweight='bold')
plt.xlabel('Sales (in thousands of units)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('plots/1_sales_distribution.png', dpi=300)
plt.close()

# B. Channels vs Sales Scatter
channels = [c for c in ['Tv', 'Radio', 'Newspaper'] if c in df.columns]
fig, axes = plt.subplots(1, len(channels), figsize=(18, 5))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

for i, channel in enumerate(channels):
    sns.regplot(x=df[channel], y=df['Sales'], ax=axes[i], color=colors[i],
                scatter_kws={'alpha': 0.6}, line_kws={'color': 'darkred', 'linewidth': 2})
    axes[i].set_title(f'{channel} Ad Spend vs Sales', fontsize=12, fontweight='bold')
    axes[i].set_xlabel(f'{channel} Budget ($ in thousands)')
    axes[i].set_ylabel('Sales')

plt.tight_layout()
plt.savefig('plots/2_channels_vs_sales.png', dpi=300)
plt.close()

# C. Correlation Heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".3f", linewidths=1)
plt.title('Correlation Matrix', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/3_correlation_heatmap.png', dpi=300)
plt.close()

print(" -> Visualizations saved in 'plots/' directory.")

# ----------------------------------------------------
# 4. PREPROCESSING & TRAIN-TEST SPLIT
# ----------------------------------------------------
print("\n[4/7] Splitting & Scaling Data...")
feature_cols = [c for c in df.columns if c.lower() != 'sales']
X = df[feature_cols]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f" -> Training Samples: {X_train.shape[0]} | Testing Samples: {X_test.shape[0]}")

# ----------------------------------------------------
# 5. MULTI-MODEL BENCHMARKING
# ----------------------------------------------------
print("\n[5/7] Training & Benchmarking Models...")
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.05),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = []
fitted_models = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })
    fitted_models[name] = model

benchmark_df = pd.DataFrame(results).sort_values(by="R2 Score", ascending=False)
print("\n=======================================================")
print("             MODEL BENCHMARK RESULTS")
print("=======================================================")
print(benchmark_df.to_string(index=False))

best_model_name = benchmark_df.iloc[0]['Model']
best_model = fitted_models[best_model_name]
print(f"\n[BEST MODEL]: {best_model_name} (R2 Score = {benchmark_df.iloc[0]['R2 Score']:.4f})")

# ----------------------------------------------------
# 6. RESIDUALS & FEATURE IMPORTANCE
# ----------------------------------------------------
print("\n[6/7] Analyzing Residuals & Feature Importances...")
y_pred_best = best_model.predict(X_test_scaled)
residuals = y_test - y_pred_best

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(y_test, y_pred_best, color='#1f77b4', edgecolor='k', alpha=0.8, s=60)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2.5)
axes[0].set_title(f'Actual vs Predicted ({best_model_name})', fontweight='bold')
axes[0].set_xlabel('Actual Sales')
axes[0].set_ylabel('Predicted Sales')

sns.histplot(residuals, kde=True, ax=axes[1], color='#e74c3c')
axes[1].axvline(0, color='black', linestyle='--')
axes[1].set_title('Residuals Distribution', fontweight='bold')
axes[1].set_xlabel('Error (Actual - Predicted)')

plt.tight_layout()
plt.savefig('plots/4_residual_analysis.png', dpi=300)
plt.close()

# Feature importance
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
elif hasattr(best_model, 'coef_'):
    importances = np.abs(best_model.coef_)
else:
    importances = [1 / len(feature_cols)] * len(feature_cols)

feat_imp_df = pd.DataFrame({'Feature': feature_cols, 'Importance': importances}).sort_values(by='Importance', ascending=False)
plt.figure(figsize=(6, 4))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
plt.title(f'Feature Importance ({best_model_name})', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/5_feature_importance.png', dpi=300)
plt.close()

# ----------------------------------------------------
# 7. MODEL EXPORT & SAMPLE INFERENCE
# ----------------------------------------------------
pipeline_bundle = {
    'scaler': scaler,
    'model': best_model,
    'model_name': best_model_name,
    'feature_names': feature_cols,
    'metrics': benchmark_df.iloc[0].to_dict()
}

joblib.dump(pipeline_bundle, 'sales_model_pipeline.pkl')
print("\n[7/7] Pipeline Bundle saved to 'sales_model_pipeline.pkl'")

# Sample inference
sample_input = pd.DataFrame([{'Tv': 180.0, 'Radio': 35.0, 'Newspaper': 20.0}])
sample_scaled = scaler.transform(sample_input)
pred = best_model.predict(sample_scaled)[0]

print("\n--- Sample Prediction Test ---")
print(f"Ad Spend: TV=$180k, Radio=$35k, Newspaper=$20k")
print(f"Predicted Sales: {pred:.2f} thousand units")
print("\n[SUCCESS] Project Execution Complete!")
