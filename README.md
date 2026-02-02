# 🎵 Spotify Vibe: Hit Predictor & Dashboard

## Overview
**Spotify Vibe** is an intelligent web application designed to analyze music tracks and predict their potential to become chart-topping hits. Beyond prediction, it serves as a comprehensive dashboard for exploring global music trends and analyzing the "audio dna" of songs across different languages.

## ✨ Features

### 1. 🚀 Hit Predictor
*   **AI-Powered Analysis**: Uses a machine learning model (XGBoost) to calculate the probability of a song being a "Hit".
*   **Interactive Controls**: Adjust features like Danceability, Energy, Valence, and Tempo in real-time.
*   **Explainable AI**: Visualizes which audio features contributed most to the prediction using SHAP values.

### 2. 🌍 Global Trends
*   **Language Insights**: Visualize which languages are dominating streaming numbers globally.
*   **Artist Leaderboard**: Track the most popular artists based on average song popularity and output.

### 3. 🔬 Audio Lab
*   **Audio Genome**: Compare the average audio signatures (e.g., how "danceable" is Spanish vs. Hindi music?) using Radar Charts.
*   **Energy vs. Mood**: Interactive scatter plot exploring the relationship between a song's positivity (Valence) and intensity (Energy), colored by language.

## 🛠️ Tech Stack
*   **Frontend**: Streamlit (Python)
*   **Data Processing**: Pandas, NumPy
*   **Machine Learning**: Scikit-Learn, XGBoost, SHAP
*   **Visualization**: Plotly, Matplotlib

## 🚀 Getting Started

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/rishidadia/CaseStudy.git
    cd CaseStudy
    ```

2.  **Install dependencies**:
    ```bash
    pip install streamlit pandas plotly shap xgboost matplotlib
    ```

3.  **Run the application**:
    ```bash
    streamlit run app.py
    ```

## 📂 Data Sources
*   `all_languages_songs.csv`: Comprehensive dataset of songs across multiple languages with audio features.
*   `xgb_hit_model.pkl`: Pre-trained prediction model.

## 🧹 Data Pipeline & Modeling
The core logic resides in `model.ipynb`, where we process raw data from multiple sources to train the hit predictor.

### 1. Data Collection & Cleaning
*   **Aggregated Sources**: Combined dataset of regional songs (Hindi, Bengali, Punjabi, etc.) with international tracks (`track_data_final.csv`).
*   **Normalization**: Standardized column names (snake_case) and converted units (e.g., Minutes to Milliseconds for duration).
*   **Feature Engineering**:
    *   Created a `source` feature: `1` for Indian regional music, `0` for International.
    *   Selected key audio features: `danceability`, `energy`, `valence`, `tempo`, `loudness`, `acousticness`, `speechiness`.

### 2. Model Training (XGBoost)
*   **Target Definition**: Defined a "Hit" as any track in the top **30% of popularity** (70th percentile threshold).
*   **Algorithm**: Trained an **XGBoost Classifier** to predict this binary target.
*   **Optimization**: Used **Optuna** for hyperparameter tuning, optimizing for F1-score and Accuracy.
*   **Handling Imbalance**: Applied `scale_pos_weight` to ensure the model doesn't bias towards the majority class (non-hits).
