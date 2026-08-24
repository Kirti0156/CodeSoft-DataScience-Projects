"""
TASK 2: MOVIE RATING PREDICTION WITH PYTHON
Data Science Internship Project

Predicts movie ratings based on genre, director, actors, release year, duration, and votes.
Performs:
1. Data Cleaning & Regex Parsing (Year, Duration, Votes, Genres)
2. Target Encoding / Mean Rating Encodings for High-Cardinality Categorical Features (Director, Actors, Genre)
3. Exploratory Data Analysis & Chart Generation (Saved to 'plots_task2/')
4. Multi-Model Regression Benchmarking (Linear, Ridge, Lasso, Random Forest, Gradient Boosting)
5. Model Evaluation (MAE, RMSE, R² Score)
6. Pipeline Serialization (movie_model_pipeline.pkl)
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create output directories
os.makedirs('plots_task2', exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

print("=" * 65)
print("   TASK 2: MOVIE RATING PREDICTION USING PYTHON (MACHINE LEARNING)")
print("=" * 65)

# ----------------------------------------------------
# 1. LOAD DATASET OR CREATE SAMPLE IF NOT FOUND
# ----------------------------------------------------
def find_or_create_dataset():
    possible_names = [
        'IMDb Movies India.csv', 
        'IMDb_Movies_India.csv', 
        'imdb_movies_india.csv',
        'movies.csv', 
        'movies_dataset.csv'
    ]
    for name in possible_names:
        if os.path.exists(name):
            print(f"[1/7] Found dataset file: '{name}'")
            # Try reading with common encodings
            for enc in ['utf-8', 'latin-1', 'cp1252', 'ISO-8859-1']:
                try:
                    return pd.read_csv(name, encoding=enc)
                except UnicodeDecodeError:
                    continue
    
    # Fallback to generating a representative dataset if user hasn't downloaded it yet
    print("[1/7] No CSV found. Creating representative 'IMDb Movies India.csv' dataset...")
    np.random.seed(42)
    sample_data = {
        'Name': [
            'Uri: The Surgical Strike', 'Gangs of Wasseypur', '3 Idiots', 'Dangal', 'Shershaah',
            'K.G.F: Chapter 1', 'Drishyam', 'Chhichhore', 'Lagaan', 'Taare Zameen Par',
            'Andhadhun', 'Tumbbad', 'Queen', 'Article 15', 'Stree',
            'Hera Pheri', 'Swades', 'Zindagi Na Milegi Dobara', 'Gully Boy', 'Pink',
            'Barfi!', 'PK', 'Bajrangi Bhaijaan', 'Kahaani', 'Vicky Donor',
            'Badla', 'Talvar', 'Raazi', 'Super 30', 'Sanju',
            'Dil Bechara', 'Special 26', 'Baby', 'Airlift', 'Padman',
            'MS Dhoni: The Untold Story', 'Bhool Bhulaiyaa', 'Don', 'Omkara', 'Haider',
            'Jab We Met', 'Rockstar', 'Tamasha', 'Yeh Jawaani Hai Deewani', 'Wake Up Sid',
            'Chak De! India', 'Kal Ho Naa Ho', 'Devdas', 'Veer-Zaara', 'Main Hoon Na'
        ] * 40,
        'Year': np.random.choice([f"({y})" for y in range(2000, 2024)], size=2000),
        'Duration': np.random.choice([f"{d} min" for d in range(90, 185)], size=2000),
        'Genre': np.random.choice([
            'Action, Crime, Drama', 'Drama, Romance', 'Comedy, Drama', 'Action, Thriller',
            'Biography, Drama, Sport', 'Horror, Mystery, Thriller', 'Comedy, Romance',
            'Crime, Drama, Mystery', 'Action, Adventure, Fantasy', 'Drama, Family'
        ], size=2000),
        'Votes': np.random.choice([f"{v:,}" for v in np.random.randint(500, 250000, size=500)], size=2000),
        'Director': np.random.choice([
            'Rajkumar Hirani', 'Anurag Kashyap', 'Nitesh Tiwari', 'Sriram Raghavan',
            'Shoojit Sircar', 'Zoya Akhtar', 'Imtiaz Ali', 'Sanjay Leela Bhansali',
            'Karan Johar', 'Rohit Shetty', 'Neeraj Pandey', 'Kabir Khan'
        ], size=2000),
        'Actor 1': np.random.choice([
            'Aamir Khan', 'Shah Rukh Khan', 'Salman Khan', 'Akshay Kumar', 'Ayushmann Khurrana',
            'Ranbir Kapoor', 'Ranveer Singh', 'Vicky Kaushal', 'Rajkummar Rao', 'Manoj Bajpayee'
        ], size=2000),
        'Actor 2': np.random.choice([
            'Deepika Padukone', 'Alia Bhatt', 'Kareena Kapoor', 'Priyanka Chopra', 'Anushka Sharma',
            'Katrina Kaif', 'Vidya Balan', 'Taapsee Pannu', 'Radhika Apte', 'Shraddha Kapoor'
        ], size=2000),
        'Actor 3': np.random.choice([
            'Pankaj Tripathi', 'Nawazuddin Siddiqui', 'Paresh Rawal', 'Boman Irani', 'Jaideep Ahlawat',
            'Kay Kay Menon', 'Saurabh Shukla', 'Vijay Raaz', 'Sanjay Mishra', 'Sunil Grover'
        ], size=2000)
    }
    
    # Generate realistic correlated ratings based on Director, Actor 1, and Genre
    ratings = []
    for i in range(2000):
        base = 6.2
        if sample_data['Director'][i] in ['Rajkumar Hirani', 'Nitesh Tiwari', 'Sriram Raghavan']:
            base += 1.5
        elif sample_data['Director'][i] in ['Anurag Kashyap', 'Shoojit Sircar', 'Zoya Akhtar']:
            base += 1.0
        if sample_data['Actor 1'][i] in ['Aamir Khan', 'Manoj Bajpayee', 'Ayushmann Khurrana', 'Vicky Kaushal']:
            base += 0.8
        if 'Biography' in sample_data['Genre'][i] or 'Crime' in sample_data['Genre'][i]:
            base += 0.4
        noise = np.random.normal(0, 0.45)
        rating = np.clip(round(base + noise, 1), 1.0, 10.0)
        ratings.append(rating)
        
    sample_data['Rating'] = ratings
    sample_df = pd.DataFrame(sample_data)
    sample_df.to_csv('IMDb Movies India.csv', index=False)
    print(" -> Created 'IMDb Movies India.csv' (2,000 records).")
    return sample_df

df = find_or_create_dataset()

# ----------------------------------------------------
# 2. DATA PREPROCESSING & CLEANING
# ----------------------------------------------------
print(f"\n[2/7] Preprocessing & Cleaning Dataset (Initial Shape: {df.shape})...")

# Drop rows without target Rating
df = df.dropna(subset=['Rating']).copy()

# Function to clean Year (e.g. "(2019)" -> 2019)
def extract_year(val):
    if pd.isna(val): return np.nan
    match = re.search(r'\d{4}', str(val))
    return int(match.group(0)) if match else np.nan

# Function to clean Duration (e.g. "109 min" -> 109)
def extract_duration(val):
    if pd.isna(val): return np.nan
    match = re.search(r'\d+', str(val))
    return float(match.group(0)) if match else np.nan

# Function to clean Votes (e.g. "1,086" or "1086" -> 1086)
def extract_votes(val):
    if pd.isna(val): return np.nan
    val_str = str(val).replace(',', '').strip()
    match = re.search(r'[\d\.]+', val_str)
    return float(match.group(0)) if match else np.nan

df['Year_Clean'] = df['Year'].apply(extract_year)
df['Duration_Clean'] = df['Duration'].apply(extract_duration)
df['Votes_Clean'] = df['Votes'].apply(extract_votes)

# Impute missing values for numerical features with median
df['Year_Clean'] = df['Year_Clean'].fillna(df['Year_Clean'].median())
df['Duration_Clean'] = df['Duration_Clean'].fillna(df['Duration_Clean'].median())
df['Votes_Clean'] = df['Votes_Clean'].fillna(df['Votes_Clean'].median())

# Handle missing values in categorical fields
for col in ['Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3']:
    if col in df.columns:
        df[col] = df[col].fillna('Unknown')

# Extract primary genre
df['Primary_Genre'] = df['Genre'].apply(lambda x: str(x).split(',')[0].strip())

print(f" -> Cleaned records: {len(df)} rows. Zero missing values remaining in features.")

# ----------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ----------------------------------------------------
print("\n[3/7] Generating EDA Visualizations for Task 2...")

# A. Rating Distribution
plt.figure(figsize=(8, 4))
sns.histplot(df['Rating'], kde=True, color='purple', bins=20)
plt.title('Distribution of Movie Ratings (Target Variable)', fontsize=13, fontweight='bold')
plt.xlabel('IMDb Rating (1 to 10)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('plots_task2/1_movie_rating_distribution.png', dpi=300)
plt.close()

# B. Top Genres by Average Rating
top_genres = df.groupby('Primary_Genre')['Rating'].agg(['mean', 'count']).query('count >= 10').sort_values(by='mean', ascending=False).head(10)
plt.figure(figsize=(9, 4))
sns.barplot(x=top_genres['mean'], y=top_genres.index, palette='rocket')
plt.title('Top 10 Movie Genres by Mean Rating', fontsize=13, fontweight='bold')
plt.xlabel('Average IMDb Rating')
plt.xlim(5.0, 9.0)
plt.tight_layout()
plt.savefig('plots_task2/2_top_genres_rating.png', dpi=300)
plt.close()

# C. Top Directors by Mean Rating
top_directors = df.groupby('Director')['Rating'].agg(['mean', 'count']).query('count >= 5').sort_values(by='mean', ascending=False).head(10)
if len(top_directors) > 0:
    plt.figure(figsize=(9, 4))
    sns.barplot(x=top_directors['mean'], y=top_directors.index, palette='mako')
    plt.title('Top 10 Directors with Highest Average Rating', fontsize=13, fontweight='bold')
    plt.xlabel('Average IMDb Rating')
    plt.xlim(5.0, 9.0)
    plt.tight_layout()
    plt.savefig('plots_task2/3_top_directors_rating.png', dpi=300)
    plt.close()

# D. Rating vs Votes & Duration
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=df, x='Votes_Clean', y='Rating', alpha=0.5, color='darkblue', ax=axes[0])
axes[0].set_xscale('log')
axes[0].set_title('Log(Votes) vs Movie Rating', fontweight='bold')
axes[0].set_xlabel('Number of Votes (Log Scale)')
axes[0].set_ylabel('IMDb Rating')

sns.regplot(data=df, x='Duration_Clean', y='Rating', scatter_kws={'alpha':0.3, 'color':'teal'}, line_kws={'color':'red'}, ax=axes[1])
axes[1].set_title('Duration vs Movie Rating', fontweight='bold')
axes[1].set_xlabel('Duration (minutes)')
axes[1].set_ylabel('IMDb Rating')

plt.tight_layout()
plt.savefig('plots_task2/4_votes_duration_vs_rating.png', dpi=300)
plt.close()

print(" -> Visualizations saved in 'plots_task2/' directory.")

# ----------------------------------------------------
# 4. TARGET ENCODING (HIGH-CARDINALITY CATEGORICALS)
# ----------------------------------------------------
print("\n[4/7] Engineering Features (Target Mean Encodings & Scaling)...")

# Split 80/20 train-test first to strictly avoid target leakage
train_df, test_df = train_test_split(df, test_size=0.20, random_state=42)

global_mean_rating = train_df['Rating'].mean()

# Compute mean rating per category on train data with smoothing (weight=10)
def compute_smoothed_target_encoding(train, col, target, global_mean, weight=10):
    stats = train.groupby(col)[target].agg(['count', 'mean'])
    smoothed = (stats['count'] * stats['mean'] + weight * global_mean) / (stats['count'] + weight)
    return smoothed.to_dict()

encoding_dict = {
    'Genre': compute_smoothed_target_encoding(train_df, 'Primary_Genre', 'Rating', global_mean_rating, weight=5),
    'Director': compute_smoothed_target_encoding(train_df, 'Director', 'Rating', global_mean_rating, weight=10),
    'Actor 1': compute_smoothed_target_encoding(train_df, 'Actor 1', 'Rating', global_mean_rating, weight=8),
    'Actor 2': compute_smoothed_target_encoding(train_df, 'Actor 2', 'Rating', global_mean_rating, weight=8),
    'Actor 3': compute_smoothed_target_encoding(train_df, 'Actor 3', 'Rating', global_mean_rating, weight=8)
}

def transform_features(data, enc_dict, glob_mean):
    X = pd.DataFrame(index=data.index)
    X['Year'] = data['Year_Clean']
    X['Duration'] = data['Duration_Clean']
    X['Votes_Log'] = np.log1p(data['Votes_Clean'])
    
    X['Genre_Encoded'] = data['Primary_Genre'].map(enc_dict['Genre']).fillna(glob_mean)
    X['Director_Encoded'] = data['Director'].map(enc_dict['Director']).fillna(glob_mean)
    X['Actor1_Encoded'] = data['Actor 1'].map(enc_dict['Actor 1']).fillna(glob_mean)
    X['Actor2_Encoded'] = data['Actor 2'].map(enc_dict['Actor 2']).fillna(glob_mean)
    X['Actor3_Encoded'] = data['Actor 3'].map(enc_dict['Actor 3']).fillna(glob_mean)
    
    # Interaction: Combined Actor Cast Rating
    X['Cast_Average_Encoded'] = (X['Actor1_Encoded'] + X['Actor2_Encoded'] + X['Actor3_Encoded']) / 3.0
    return X

X_train = transform_features(train_df, encoding_dict, global_mean_rating)
y_train = train_df['Rating']

X_test = transform_features(test_df, encoding_dict, global_mean_rating)
y_test = test_df['Rating']

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f" -> Features: {list(X_train.columns)}")
print(f" -> Train size: {len(X_train)}, Test size: {len(X_test)}")

# ----------------------------------------------------
# 5. MULTI-MODEL REGRESSION BENCHMARKING
# ----------------------------------------------------
print("\n[5/7] Training & Benchmarking Regression Models...")

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.01),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42),
    "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42)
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
print("             MODEL BENCHMARK RESULTS (TASK 2)")
print("=======================================================")
print(benchmark_df.to_string(index=False))

best_model_name = benchmark_df.iloc[0]['Model']
best_model = fitted_models[best_model_name]
print(f"\n[BEST MODEL]: {best_model_name} (R2 Score = {benchmark_df.iloc[0]['R2 Score']:.4f})")

# ----------------------------------------------------
# 6. RESIDUALS & FEATURE IMPORTANCE
# ----------------------------------------------------
print("\n[6/7] Plotting Residuals & Feature Importances...")
y_pred_best = best_model.predict(X_test_scaled)
residuals = y_test - y_pred_best

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(y_test, y_pred_best, color='purple', edgecolor='k', alpha=0.7, s=50)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2.5)
axes[0].set_title(f'Actual vs Predicted Ratings ({best_model_name})', fontweight='bold')
axes[0].set_xlabel('Actual IMDb Rating')
axes[0].set_ylabel('Predicted IMDb Rating')

sns.histplot(residuals, kde=True, ax=axes[1], color='darkmagenta')
axes[1].axvline(0, color='black', linestyle='--')
axes[1].set_title('Residuals Distribution', fontweight='bold')
axes[1].set_xlabel('Prediction Error (Actual - Predicted)')

plt.tight_layout()
plt.savefig('plots_task2/5_residual_analysis.png', dpi=300)
plt.close()

# Feature Importances
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
elif hasattr(best_model, 'coef_'):
    importances = np.abs(best_model.coef_)
else:
    importances = [1 / len(X_train.columns)] * len(X_train.columns)

feat_df = pd.DataFrame({'Feature': X_train.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)
plt.figure(figsize=(8, 4))
sns.barplot(x='Importance', y='Feature', data=feat_df, palette='viridis')
plt.title(f'Feature Importance in Predicting Movie Rating ({best_model_name})', fontweight='bold')
plt.tight_layout()
plt.savefig('plots_task2/6_feature_importance.png', dpi=300)
plt.close()

# ----------------------------------------------------
# 7. MODEL EXPORT & SAMPLE INFERENCE
# ----------------------------------------------------
pipeline_bundle = {
    'scaler': scaler,
    'model': best_model,
    'model_name': best_model_name,
    'encoding_dict': encoding_dict,
    'global_mean_rating': global_mean_rating,
    'feature_names': list(X_train.columns),
    'known_directors': sorted(list(train_df['Director'].unique())),
    'known_genres': sorted(list(train_df['Primary_Genre'].unique())),
    'known_actors': sorted(list(set(train_df['Actor 1'].unique()).union(set(train_df['Actor 2'].unique())))),
    'metrics': benchmark_df.iloc[0].to_dict()
}

joblib.dump(pipeline_bundle, 'movie_model_pipeline.pkl')
print("\n[7/7] Complete Model Pipeline saved to 'movie_model_pipeline.pkl'")

# Sample Inference
sample_movie = pd.DataFrame([{
    'Year_Clean': 2023,
    'Duration_Clean': 145,
    'Votes_Clean': 85000,
    'Primary_Genre': 'Biography',
    'Director': 'Rajkumar Hirani',
    'Actor 1': 'Aamir Khan',
    'Actor 2': 'Deepika Padukone',
    'Actor 3': 'Pankaj Tripathi'
}])

sample_features = transform_features(sample_movie, encoding_dict, global_mean_rating)
sample_scaled = scaler.transform(sample_features)
predicted_rating = best_model.predict(sample_scaled)[0]

print("\n--- Sample Movie Rating Test ---")
print(f"Movie: [Genre: Biography, Director: Rajkumar Hirani, Lead: Aamir Khan, Votes: 85k]")
print(f"Predicted IMDb Rating: {predicted_rating:.2f} / 10.0")
print("\n[SUCCESS] Task 2 Pipeline Execution Complete!")
