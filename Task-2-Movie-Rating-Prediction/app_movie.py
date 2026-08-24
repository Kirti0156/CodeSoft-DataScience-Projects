import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Movie Rating Predictor",
    page_icon="🎬",
    layout="wide"
)

# Header
st.title("🎬 Movie Rating Prediction with Python")
st.markdown("""
Estimate the expected **IMDb rating** of a movie based on its **Genre**, **Director**, **Cast**, **Duration**, and **Release Year**.
""")

# Load saved pipeline
PIPELINE_PATH = "movie_model_pipeline.pkl"

if not os.path.exists(PIPELINE_PATH):
    st.warning("⚠️ Trained model pipeline not found. Please run `python task2.py` in your terminal to train and save the model first.")
    st.stop()

pipeline = joblib.load(PIPELINE_PATH)
model = pipeline['model']
scaler = pipeline['scaler']
encoding_dict = pipeline['encoding_dict']
global_mean = pipeline['global_mean_rating']
known_directors = pipeline.get('known_directors', ['Rajkumar Hirani', 'Anurag Kashyap', 'Nitesh Tiwari', 'Sriram Raghavan', 'Shoojit Sircar', 'Zoya Akhtar', 'Other'])
known_genres = pipeline.get('known_genres', ['Action', 'Drama', 'Comedy', 'Crime', 'Biography', 'Horror', 'Romance', 'Thriller'])
known_actors = pipeline.get('known_actors', ['Aamir Khan', 'Shah Rukh Khan', 'Deepika Padukone', 'Ayushmann Khurrana', 'Ranbir Kapoor', 'Alia Bhatt', 'Vicky Kaushal', 'Pankaj Tripathi', 'Other'])

# Sidebar Information
st.sidebar.header("📌 Project Details")
st.sidebar.info(
    f"""
    **Internship Project:** Task 2 — Movie Rating Prediction
    **Active ML Model:** {pipeline.get('model_name', 'Gradient Boosting Regressor')}
    **Target Variable:** IMDb Rating (1.0 to 10.0)
    """
)
st.sidebar.markdown("---")
st.sidebar.subheader("💡 Key Insights")
st.sidebar.markdown(
    """
    - **Director Track Record:** Strongest predictor of final movie rating.
    - **Lead Cast Performance:** Substantially boosts audience appreciation.
    - **Genre & Tone:** Biographies & thoughtful dramas historically score higher.
    """
)

# Main Form: Two columns
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("🎥 Movie Attributes")
    
    movie_name = st.text_input("Movie Title", value="Project Milestone")
    
    genre = st.selectbox("Primary Genre", options=known_genres, index=0 if 'Drama' not in known_genres else known_genres.index('Drama'))
    
    director = st.selectbox("Director", options=known_directors + ['Other'], index=0)
    
    actor1 = st.selectbox("Lead Actor 1", options=known_actors + ['Other'], index=0)
    actor2 = st.selectbox("Lead Actor 2", options=known_actors + ['Other'], index=1 if len(known_actors) > 1 else 0)
    actor3 = st.selectbox("Supporting Actor 3", options=known_actors + ['Other'], index=2 if len(known_actors) > 2 else 0)
    
    year = st.number_input("Release Year", min_value=1950, max_value=2030, value=2024, step=1)
    duration = st.slider("Duration (minutes)", min_value=60, max_value=240, value=140, step=5)
    votes = st.number_input("Anticipated Number of Votes", min_value=100, max_value=1000000, value=50000, step=1000)

with col2:
    st.subheader("⭐ Predicted Rating & Diagnostics")
    
    # Transform input using target encodings
    sample_df = pd.DataFrame([{
        'Year_Clean': year,
        'Duration_Clean': duration,
        'Votes_Clean': votes,
        'Primary_Genre': genre,
        'Director': director,
        'Actor 1': actor1,
        'Actor 2': actor2,
        'Actor 3': actor3
    }])
    
    def transform_single(data, enc_dict, glob_mean):
        X = pd.DataFrame(index=data.index)
        X['Year'] = data['Year_Clean']
        X['Duration'] = data['Duration_Clean']
        X['Votes_Log'] = np.log1p(data['Votes_Clean'])
        
        X['Genre_Encoded'] = data['Primary_Genre'].map(enc_dict['Genre']).fillna(glob_mean)
        X['Director_Encoded'] = data['Director'].map(enc_dict['Director']).fillna(glob_mean)
        X['Actor1_Encoded'] = data['Actor 1'].map(enc_dict['Actor 1']).fillna(glob_mean)
        X['Actor2_Encoded'] = data['Actor 2'].map(enc_dict['Actor 2']).fillna(glob_mean)
        X['Actor3_Encoded'] = data['Actor 3'].map(enc_dict['Actor 3']).fillna(glob_mean)
        
        X['Cast_Average_Encoded'] = (X['Actor1_Encoded'] + X['Actor2_Encoded'] + X['Actor3_Encoded']) / 3.0
        return X

    transformed_X = transform_single(sample_df, encoding_dict, global_mean)
    scaled_X = scaler.transform(transformed_X)
    pred_rating = np.clip(model.predict(scaled_X)[0], 1.0, 10.0)
    
    st.markdown(f"""
    <div style="background-color: #1e1e2f; padding: 20px; border-radius: 12px; border-left: 6px solid #9c27b0; text-align: center; margin-bottom: 20px;">
        <h3 style="color: #ffffff; margin: 0;">Predicted IMDb Rating</h3>
        <h1 style="color: #ffb74d; font-size: 3rem; margin: 10px 0;">⭐ {pred_rating:.1f} <span style="font-size: 1.5rem; color: #b0bec5;">/ 10</span></h1>
        <p style="color: #b0bec5; margin: 0;">Movie: <b>{movie_name}</b> | Genre: <b>{genre}</b></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature influence breakdown
    st.write("#### 📊 Estimated Influence Breakdown")
    feature_influences = pd.DataFrame({
        "Component": ["Director Track Record", "Cast Average", "Genre Baseline", "Global Mean"],
        "Expected Rating Influence": [
            round(transformed_X['Director_Encoded'].values[0], 2),
            round(transformed_X['Cast_Average_Encoded'].values[0], 2),
            round(transformed_X['Genre_Encoded'].values[0], 2),
            round(global_mean, 2)
        ]
    })
    st.table(feature_influences)

st.markdown("---")
st.caption("Data Science Internship Task 2 — Movie Rating Prediction using Python & Scikit-Learn.")
