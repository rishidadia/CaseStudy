import streamlit as st

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Hit Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# SPOTIFY VIBE CSS
# --------------------------------------------------
st.markdown(
    """
    <style>
    /* IMPORT FONTS */
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;600;700&display=swap');

    /* GLOBAL RESET & BASICS */
    * {
        font-family: 'Montserrat', sans-serif !important;
    }
    
    .stApp {
        background-color: #121212 !important; /* Spotify Dark Background */
        color: #FFFFFF;
    }

    /* REMOVE DEFAULT STREAMLIT PADDING/MARGINS FOR CLEANER LOOK */
    .block-container {
        padding-top: 3rem;
        padding-bottom: 5rem;
    }

    /* HEADERS */
    h1, h2, h3, h4, h5, h6 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    .page-title {
        font-size: 48px;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #FFFFFF;
        margin-bottom: 0px;
    }

    .page-subtitle {
        font-size: 18px;
        font-weight: 400;
        color: #B3B3B3; /* Spotify Grey */
        margin-bottom: 40px;
    }

    .section-header {
        font-size: 24px;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 20px;
        border-bottom: 1px solid #282828;
        padding-bottom: 10px;
    }

    /* CARDS */
    .spotify-card {
        background-color: #181818;
        padding: 24px;
        border-radius: 8px;
        margin-bottom: 24px;
        transition: background-color 0.3s ease;
    }
    
    .spotify-card:hover {
        background-color: #282828;
    }

    /* CUSTOM COMPONENT STYLING */
    
    /* SLIDERS */
    .stSlider > div > div > div > div {
        background-color: #1DB954 !important; /* Spotify Green */
        border-color: #1DB954 !important;
    }
    
    /* WIDGET LABELS */
    .stSlider label, .stSelectbox label {
        color: #B3B3B3 !important;
        font-size: 14px !important;
        font-weight: 600 !important;
    }
    
    /* NUMBER DISPLAY */
    div[data-testid="stMarkdownContainer"] p {
        font-size: 1rem;
    }

    /* BUTTONS */
    .stButton > button {
        background-color: #1DB954 !important;
        color: #000000 !important; 
        font-weight: 700 !important;
        border-radius: 500px !important; /* Pill shape */
        border: none !important;
        padding: 12px 32px !important;
        font-size: 16px !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: transform 0.1s ease, filter 0.2s ease;
    }

    .stButton > button:hover {
        transform: scale(1.04);
        filter: brightness(1.1);
    }
    
    .stButton > button:active {
        transform: scale(1.0);
        filter: brightness(0.9);
    }

    /* TABS */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
        background-color: transparent;
        border: none;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border: none !important;
        color: #B3B3B3 !important;
        font-weight: 700 !important;
        font-size: 16px !important;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #FFFFFF !important;
        border-bottom: 3px solid #1DB954 !important;
    }
    
    /* PLOTS AND CHARTS BG */
    div[data-testid="stImage"] {
        background-color: transparent;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# APP LAYOUT
# --------------------------------------------------

st.markdown("<div class='page-title'>Hit Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='page-subtitle'>Will your next song be a chart-topper?</div>", unsafe_allow_html=True)

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("all_languages_songs.csv")
        # Basic cleaning
        df.columns = [c.lower().strip() for c in df.columns]
        # Remove massive outliers or nulls if critical
        df = df.dropna(subset=['danceability', 'energy', 'valence', 'popularity'])
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return pd.DataFrame() # Return empty if fails

df_songs = load_data()


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------
try:
    model = joblib.load("xgb_hit_model.pkl")
    THRESHOLD = joblib.load("hit_threshold.pkl")
    model_loaded = True
except Exception as e:
    st.error(f"Error loading model files: {e}")
    model_loaded = False

# --------------------------------------------------
# MAIN TABS
# --------------------------------------------------
tab1, tab2, tab3 = st.tabs(["HIT PREDICTOR", "GLOBAL TRENDS", "AUDIO LAB"])

# ==========================================
# TAB 1: HIT PREDICTOR (Existing Logic)
# ==========================================
with tab1:
    if not model_loaded:
        st.warning("Model not available. Please allow loading or check files.")
    else:
        # Split into two main columns: Controls (Left) and Results (Right)
        col_controls, col_results = st.columns([1.2, 1], gap="large")
        
        with col_controls:
            st.markdown("<div class='section-header'>Track Features</div>", unsafe_allow_html=True)
            
            with st.container():
                st.markdown("<div class='spotify-card'>", unsafe_allow_html=True)
                
                c1, c2 = st.columns(2)
                with c1:
                    duration_ms = st.slider("Duration (sec)", 10, 600, 210, 5)
                    danceability = st.slider("Danceability", 0.0, 1.0, 0.7, 0.01)
                    energy = st.slider("Energy", 0.0, 1.0, 0.65, 0.01)
                    acousticness = st.slider("Acousticness", 0.0, 1.0, 0.1, 0.01)
                    liveness = st.slider("Liveness", 0.0, 1.0, 0.15, 0.01)
                    
                with c2:
                    loudness = st.slider("Loudness (dB)", -60.0, 0.0, -5.0, 0.5)
                    speechiness = st.slider("Speechiness", 0.0, 1.0, 0.05, 0.01)
                    tempo = st.slider("Tempo (BPM)", 50.0, 220.0, 120.0, 1.0)
                    valence = st.slider("Valence", 0.0, 1.0, 0.5, 0.01)
                    source = st.selectbox("Market Region", ["Indian", "International"])
        
                source_val = 0 if source == "Indian" else 1
                
                st.markdown("</div>", unsafe_allow_html=True) # End Card
        
            # Prepare DataFrame
            input_df = pd.DataFrame([{
                "acousticness": acousticness,
                "danceability": danceability,
                "duration_ms": duration_ms * 1000,
                "energy": energy,
                "liveness": liveness,
                "loudness": loudness,
                "speechiness": speechiness,
                "tempo": tempo,
                "valence": valence,
                "source": source_val
            }])
            
            # Predict Button (Centered)
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Analyze Track Potential"):
                do_predict = True
            else:
                do_predict = False
        
        
        with col_results:
            st.markdown("<div class='section-header'>Analysis</div>", unsafe_allow_html=True)
            
            if do_predict:
                st.markdown("<div class='spotify-card'>", unsafe_allow_html=True)
                
                prob = model.predict_proba(input_df)[0][1]
                hit = prob >= THRESHOLD
                
                # Display Result
                st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
                if hit:
                    st.markdown(f"<h1 style='color: #1DB954; font-size: 64px; margin-bottom: 0;'>{prob*100:.1f}%</h1>", unsafe_allow_html=True)
                    st.markdown("<h3 style='color: #1DB954;'>POTENTIAL HIT 🚀</h3>", unsafe_allow_html=True)
                    st.write("This track has strong characteristics of a chart-topper.")
                else:
                    st.markdown(f"<h1 style='color: #B3B3B3; font-size: 64px; margin-bottom: 0;'>{prob*100:.1f}%</h1>", unsafe_allow_html=True)
                    st.markdown("<h3 style='color: #FFFFFF;'>MODERATE REACH</h3>", unsafe_allow_html=True)
                    st.write("This track might need some tuning to reach a wider audience.")
                st.markdown("</div>", unsafe_allow_html=True)
                
                st.markdown("<hr style='border-color: #282828; margin: 20px 0;'>", unsafe_allow_html=True)
        
                # SHAP Analysis
                st.markdown("<h5 style='color: #FFFFFF; text-align: center; margin-bottom: 15px;'>Key Influencing Factors</h5>", unsafe_allow_html=True)
                
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(input_df)
        
                # Custom Matplotlib Style for Spotify Dark Theme
                plt.style.use('dark_background')
                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_facecolor('#181818') # Match card bg
                ax.set_facecolor('#181818')
                
                shap.bar_plot(
                    shap_values[0],
                    feature_names=input_df.columns,
                    show=False,
                    max_display=5
                )
                
                # Tweak plot colors
                for text in ax.texts:
                    text.set_color("#B3B3B3")
                    text.set_fontsize(10)
                
                ax.tick_params(colors='#B3B3B3', labelsize=10)
                ax.spines['bottom'].set_color('#181818')
                ax.spines['top'].set_color('#181818') 
                ax.spines['left'].set_color('#181818')
                ax.spines['right'].set_color('#181818')
                
                st.pyplot(fig, use_container_width=True)
                
                st.markdown("</div>", unsafe_allow_html=True) # End Card
            else:
                # Empty state / Placeholder
                st.markdown("<div class='spotify-card' style='text-align: center; color: #B3B3B3; padding: 40px;'>", unsafe_allow_html=True)
                st.markdown("<h3>Ready to Analyze</h3>", unsafe_allow_html=True)
                st.write("Adjust the track features on the left and hit the button to see the hit probability.")
                st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# TAB 2: GLOBAL TRENDS
# ==========================================
with tab2:
    if df_songs.empty:
        st.warning("Data not loaded.")
    else:
        st.markdown("<div class='section-header'>Global Trends</div>", unsafe_allow_html=True)
        
        # Row 1: Top Languages
        st.markdown("### 🌍 Top Languages by Streams")
        
        # Group by language
        lang_stats = df_songs.groupby('language')['stream'].sum().reset_index()
        lang_stats = lang_stats.sort_values(by="stream", ascending=False).head(10)
        
        fig_lang = px.bar(
            lang_stats, 
            y='language', 
            x='stream', 
            orientation='h',
            text_auto='.2s',
            color='stream',
            color_continuous_scale=['#1db954', '#1ed760'] # Spotify greens
        )
        
        fig_lang.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#B3B3B3'),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False, title=None),
            showlegend=False
        )
        st.plotly_chart(fig_lang, use_container_width=True)

        # Row 2: Top Artists
        st.markdown("### 🎤 Trending Artists")
        
        # Clean artist column slightly (handle multiples)
        # Using a simple aggregation for now
        artist_stats = df_songs.groupby('singer').agg({'popularity': 'mean', 'song_name': 'count'}).reset_index()
        artist_stats = artist_stats[artist_stats['song_name'] > 5] # Filter for artists with at least 5 songs
        top_artists = artist_stats.sort_values(by='popularity', ascending=False).head(10)
        
        st.dataframe(
            top_artists[['singer', 'popularity', 'song_name']].rename(columns={'singer': 'Artist', 'popularity': 'Avg Popularity', 'song_name': 'Track Count'}),
            use_container_width=True,
            hide_index=True
        )

# ==========================================
# TAB 3: AUDIO LAB
# ==========================================
with tab3:
    if df_songs.empty:
        st.warning("Data not loaded.")
    else:
        st.markdown("<div class='section-header'>Audio Lab</div>", unsafe_allow_html=True)

        col_a1, col_a2 = st.columns([1, 2])
        
        with col_a1:
            st.markdown("#### Audio Genome")
            st.write("Compare the average audio signature of different languages.")
            
            selected_langs = st.multiselect(
                "Select Languages to Compare", 
                options=df_songs['language'].unique(), 
                default=df_songs['language'].value_counts().index[:2].tolist()
            )
            
        with col_a2:
            if selected_langs:
                features = ['danceability', 'energy', 'acousticness', 'liveness', 'valence']
                
                fig_radar = go.Figure()
                
                for lang in selected_langs:
                    lang_data = df_songs[df_songs['language'] == lang][features].mean()
                    
                    fig_radar.add_trace(go.Scatterpolar(
                        r=lang_data.values,
                        theta=features,
                        fill='toself',
                        name=lang
                    ))

                fig_radar.update_layout(
                    polar=dict(
                        bgcolor='#181818',
                        radialaxis=dict(visible=True, range=[0, 1], gridcolor='#282828', tickfont=dict(color='#888')),
                        angularaxis=dict(gridcolor='#282828', tickfont=dict(color='#FFFFFF'))
                    ),
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#FFFFFF'),
                    margin=dict(l=40, r=40, t=20, b=20)
                )
                st.plotly_chart(fig_radar, use_container_width=True)
            else:
                st.info("Select a language to see its audio signature.")

        st.markdown("<hr style='border-color: #282828;'>", unsafe_allow_html=True)
        
        st.markdown("### ⚡ Energy vs Mood")
        
        # Scatter simple sample to avoid performance hit
        sample_df = df_songs.sample(min(2000, len(df_songs)))
        
        fig_scatter = px.scatter(
            sample_df,
            x='valence',
            y='energy',
            color='language', # interesting to see language clusters
            hover_data=['song_name', 'singer'],
            size='popularity',
            size_max=15,
            opacity=0.7,
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        
        fig_scatter.update_layout(
            xaxis_title="Valence (Sad ➡️ Happy)",
            yaxis_title="Energy (Chill ➡️ Intense)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#B3B3B3'),
            xaxis=dict(gridcolor='#282828'),
            yaxis=dict(gridcolor='#282828'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig_scatter, use_container_width=True)

