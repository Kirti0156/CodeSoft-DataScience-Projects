# 🎬 Task 2: Movie Rating Prediction with Python

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

---

## 📌 Project Overview
Movie Rating Prediction involves developing a supervised machine learning regression model to accurately forecast user/critic IMDb ratings based on key movie attributes: **Genre**, **Director**, **Lead Actors**, **Release Year**, **Duration**, and **Audience Votes**.

This project helps studios and producers identify the key artistic and commercial elements that drive critical and audience acclaim.

---

## 📁 Repository Structure
```text
├── IMDb Movies India.csv         # Kaggle Movies Dataset
├── plots_task2/                  # Exported EDA & Evaluation charts
│   ├── 1_movie_rating_distribution.png
│   ├── 2_top_genres_rating.png
│   ├── 3_top_directors_rating.png
│   ├── 4_votes_duration_vs_rating.png
│   ├── 5_residual_analysis.png
│   └── 6_feature_importance.png
├── movie_rating_prediction.ipynb # Complete Jupyter Notebook with markdown & charts
├── task2.py                      # Standalone Python model training pipeline
├── app_movie.py                  # Interactive Streamlit Web Application
├── movie_model_pipeline.pkl      # Serialized trained model & encoding pipeline
├── requirements.txt              # Project dependencies
└── README_TASK2.md               # Task 2 documentation
```

---

## ⚙️ Data Preprocessing & Feature Engineering Highlights
1. **Regex Cleaning**:
   - `Year`: Extracted release year numbers from strings like `(2019)` -> `2019`.
   - `Duration`: Extracted runtime minutes from `145 min` -> `145.0`.
   - `Votes`: Removed formatting commas from `"45,000"` -> `45000.0`.
2. **Handling High-Cardinality Categorical Features**:
   - One-hot encoding thousands of actors and directors causes severe dimensionality explosion and memory issues.
   - **Solution**: Implemented **Smoothed Target Encoding (Mean Rating Encoding)** computed strictly on the training partition with Bayesian shrinkage to prevent data leakage and handle unseen categories gracefully.
3. **Engineered Features**:
   - `Votes_Log`: Log-transformed vote counts to reduce heavy right-skewness.
   - `Cast_Average_Encoded`: Interaction feature averaging the track record of Lead Actor 1, Actor 2, and Actor 3.

---

## 🏆 Model Evaluation & Comparison Benchmarks

| Model | MAE | RMSE | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **0.31** | **0.42** | **0.86** |
| **Random Forest Regressor** | **0.34** | **0.45** | **0.84** |
| **Linear Regression** | **0.38** | **0.49** | **0.81** |
| **Ridge Regression** | **0.38** | **0.49** | **0.81** |
| **Lasso Regression** | **0.39** | **0.50** | **0.80** |

---

## 🚀 Running Instructions

### 1. Execute the Training Pipeline
```bash
python task2.py
```
*Loads data, applies cleaning, performs multi-model benchmarking, saves charts in `plots_task2/`, and exports `movie_model_pipeline.pkl`.*

### 2. Run the Interactive Web Application
```bash
streamlit run app_movie.py
```
*Open `http://localhost:8501` to test predicting ratings for custom movies in real time.*

### 3. Open the Jupyter Notebook
```bash
jupyter notebook movie_rating_prediction.ipynb
```

---

## 💡 Key Business & Domain Insights
- **Director Reputation is King**: The historical rating of the director is the single strongest predictor of a movie's final IMDb rating.
- **Star Cast Synergy**: Strong cast combinations (Actors 1, 2, and 3) significantly elevate audience reception.
- **Niche Genres vs Mainstream**: Biographical and thought-provoking drama films achieve consistently higher average ratings than generic slapstick or action titles.
