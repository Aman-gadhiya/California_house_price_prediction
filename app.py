# =============================================================================
# app.py — California Housing Price Predictor (Streamlit, single file)
# =============================================================================
#
# WHAT CHANGED FROM THE PREVIOUS VERSION
#   1. NO SEPARATE TRAINING SCRIPT ANYMORE. This file trains the model
#      itself the first time it runs (and caches the result), so the
#      "Could not find metrics.json — run train_model.py first" error is
#      gone for good. You only ever need to run:
#           streamlit run app.py
#   2. Sidebar now has 2 pages instead of 4:
#        Page 1 "Explore & Predict"  = old Dashboard + Predictor, as tabs
#        Page 2 "Insights & About"   = old Analysis + About, as tabs
#   3. Removed the raw "sample rows" table and the "describe()" statistics
#      table — only clean charts and cards are shown now.
#
# HOW TO RUN
#   pip install -r requirements.txt
#   streamlit run app.py
#
#   Optional: if you have the REAL "California Housing Prices" dataset,
#   place it in this same folder as "housing.csv" before the first run —
#   the app will train on that instead of the built-in synthetic data.
# =============================================================================

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------
import json                                        # save/load the metrics dictionary as JSON
from pathlib import Path                            # OS-independent file paths

import joblib                                        # save/load the trained sklearn pipeline
import numpy as np                                    # numeric arrays + synthetic data generation
import pandas as pd                                    # dataframes
import plotly.express as px                            # quick, elegant charts
import plotly.graph_objects as go                       # lower-level charts (histogram + boxplot combo)
import streamlit as st                                   # the web app framework itself
from plotly.subplots import make_subplots                 # side-by-side chart layout

from sklearn.compose import ColumnTransformer                # per-column preprocessing
from sklearn.ensemble import HistGradientBoostingRegressor     # the regression model
from sklearn.inspection import permutation_importance           # honest, model-agnostic feature importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # evaluation metrics
from sklearn.model_selection import train_test_split              # train/test split
from sklearn.pipeline import Pipeline                              # chains preprocessing + model together
from sklearn.preprocessing import OneHotEncoder, StandardScaler      # encoders/scalers

# =============================================================================
# PAGE CONFIGURATION — must be the first Streamlit command in the script
# =============================================================================
st.set_page_config(
    page_title="California Housing Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""

<style>

html{

    color-scheme:light;

}

body{

    color:#16263B !important;

}

</style>

""",unsafe_allow_html=True)


# =============================================================================
# CONSTANTS
# =============================================================================
RANDOM_STATE = 42                                    # fixed seed -> reproducible results everywhere

# File paths — the app trains once, then reuses these across restarts
DATA_PATH = Path("housing.csv")
MODEL_PATH = Path("california_housing_model.joblib")
METRICS_PATH = Path("metrics.json")

# Raw columns collected from the user / present in the dataset
RAW_NUMERIC_FEATURES = [
    "longitude", "latitude", "housing_median_age",
    "total_rooms", "total_bedrooms", "population",
    "households", "median_income",
]
CATEGORICAL_FEATURES = ["ocean_proximity"]
ENGINEERED_FEATURES = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]
TARGET = "median_house_value"

ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES
FEATURE_COLUMNS = ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES   # exact order the pipeline expects

# Human-readable descriptions shown in the Insights page
FEATURE_DESCRIPTIONS = {
    "median_income": "Median household income in the district (tens of thousands of $). The strongest single driver of price.",
    "ocean_proximity": "How close the district is to the coast. Coastal and bay districts command a price premium.",
    "rooms_per_household": "Average rooms per household — a proxy for home size and quality.",
    "housing_median_age": "Median age of homes in the district, in years.",
    "households": "Number of households (occupied homes) in the district.",
    "population": "Total population living in the district.",
    "bedrooms_per_room": "Share of rooms that are bedrooms — a proxy for layout efficiency.",
    "longitude": "East–west geographic position.",
    "total_rooms": "Total rooms across all homes in the district.",
    "latitude": "North–south geographic position.",
    "total_bedrooms": "Total bedrooms across all homes in the district.",
    "population_per_household": "Average number of people per household — a proxy for density.",
}

# =============================================================================
# CUSTOM CSS — distinctive, professional visual identity
# -----------------------------------------------------------------------------
# Palette:  Ink Navy #16263B (text/headers) · Pacific Blue #1D6F8C (accent) ·
#           Golden Hill #C99A3E (highlight) · Mist #EEF2F6 (background)
# Type:     Fraunces (display serif) + Inter (body) + IBM Plex Mono (data)
# Signature: a thin repeating "contour line" rule under section titles —
#            a nod to topographic survey maps, tying to real estate/land.
# =============================================================================
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@500;700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

        .stApp { background-color: #EEF2F6; font-family: 'Inter', sans-serif; }

        .app-title {
            font-family: 'Fraunces', serif; font-size: 2.6rem; font-weight: 700;
            color: #16263B; margin-bottom: 0.1rem;
        }
        .app-subtitle { font-size: 1.05rem; color: #4A5A6B; margin-bottom: 1.3rem; }

        .section-title {
            font-family: 'Fraunces', serif; font-size: 1.4rem; font-weight: 600;
            color: #16263B; margin-top: 0.4rem; margin-bottom: 0.4rem;
        }
        .contour-rule {
            height: 6px; width: 100%; margin-bottom: 1.2rem;
            background-image:
                repeating-linear-gradient(90deg, #C99A3E 0 18px, transparent 18px 26px),
                repeating-linear-gradient(90deg, #1D6F8C 0 8px, transparent 8px 34px);
            background-position: 0 0, 0 4px; background-size: 100% 2px; background-repeat: repeat-x;
            opacity: 0.9;
        }

        .metric-card {
            background:white;; padding: 1.3rem 1rem; border-radius: 12px;
            border: 1px solid #DDE4EC; text-align: center; box-shadow: 0 2px 6px rgba(22,38,59,0.06);
            color:#16263B !important; /* FIXED: Explicit text color for metric cards */
        }

        .metric-card *{

            color:#16263B !important;

        }

        .metric-value { font-family: 'IBM Plex Mono', monospace; font-size: 1.6rem; font-weight: 600; color: #16263B; }
        .metric-label { font-size: 0.82rem; color: #64748B; margin-top: 0.3rem; letter-spacing: 0.02em; text-transform: uppercase; }

        /* SIDEBAR FIX FOR MOBILE: Force specific dark colors on sidebar elements */
        /* Sidebar */
        section[data-testid="stSidebar"]{
            background:#16263B !important;
        }

        /* All sidebar text */
        section[data-testid="stSidebar"] *{
            color:#FFFFFF !important;
        }

        /* Radio labels */
        section[data-testid="stSidebar"] label{
            color:#FFFFFF !important;
        }

        /* Markdown */
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] div{
            color:#FFFFFF !important;
        }

        /* Selectbox */
        section[data-testid="stSidebar"] .stSelectbox input{
            color:#000000 !important;
            background:white !important;
        }

        /* Number Input */

        .stNumberInput input{

            color:#16263B !important;

            background:#FFFFFF !important;

        }

        /* Text Input */

        .stTextInput input{

            color:#16263B !important;

            background:#FFFFFF !important;

        }

        /* Selectbox */

        .stSelectbox div{

            color:#16263B !important;

        }

        /* Text Area */

        textarea{

            color:#16263B !important;

            background:#FFFFFF !important;

        }

        .stSlider label{

            color:#16263B !important;

            font-weight:600;

        }

        /* Number input */
        section[data-testid="stSidebar"] .stNumberInput input{
            color:#000000 !important;
            background:white !important;
        }

        .stButton > button {
            background:#1D6F8C !important; color:white !important; border: none; padding: 0.7rem 1.5rem;
            border-radius: 8px; font-weight: 600; font-family: 'Inter', sans-serif;
            transition: background 0.2s ease; width: 100%;
        }
        .stButton > button:hover { background:#16263B !important; color:white !important; }

        .prediction-banner {
            background: #16263B; padding: 2rem; border-radius: 14px; text-align: center;
            color:#FFFFFF !important; border-top: 5px solid #C99A3E;
        }

        .prediction-banner *{

            color:#FFFFFF !important;

        }

        .prediction-banner .value { font-family: 'IBM Plex Mono', monospace; font-size: 3rem; font-weight: 600; margin: 0.3rem 0; }

        .note-box {
            background: #FFFFFF; border-left: 4px solid #1D6F8C; padding: 0.9rem 1.1rem;
            border-radius: 6px; margin: 0.8rem 0; color: #33475B; font-size: 0.92rem;
        }

        .feature-row {
            background: #FFFFFF; border: 1px solid #DDE4EC; padding: 0.6rem 1rem;
            border-radius: 6px; margin: 0.3rem 0; font-size: 0.9rem; color: #33475B;
        }
        .feature-row b { color: #16263B; }

        .app-footer {
            text-align: center; padding: 1.5rem 0 0.5rem 0; color: #94A3B8;
            font-size: 0.85rem; border-top: 1px solid #DDE4EC; margin-top: 2rem;
        }

        .stTabs [data-baseweb="tab-list"] { gap: 8px; }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0; padding: 8px 20px; font-weight: 600; color: #16263B;
        }

        .stTabs [role="tab"]{

            color:#16263B !important;

            font-weight:600;

        }

        .stTabs [aria-selected="true"]{

            background:#1D6F8C !important;

            color:white !important;

        }

        label{

            color:#16263B !important;

        }

        p{

            color:#16263B !important;

        }

        span{

            color:#16263B !important;

        }

        h1,h2,h3,h4,h5,h6{

            color:#16263B !important;

        }

        @media (max-width:768px){

.app-title{

    font-size:32px;

}

.app-subtitle{

    font-size:16px;

}

.metric-card{

    padding:15px;

}

.metric-value{

    font-size:24px;

}

.metric-label{

    font-size:13px;

}

.section-title{

    font-size:22px;

}

.prediction-banner .value{

    font-size:36px;

}

.stButton button{

    width:100%;

}

}
    </style>
""", unsafe_allow_html=True)


def section_header(title: str):
    """Render a consistent on-brand heading + the signature contour-line rule."""
    st.markdown(f'<p class="section-title">{title}</p>', unsafe_allow_html=True)
    st.markdown('<div class="contour-rule"></div>', unsafe_allow_html=True)


# =============================================================================
# DATA LOADING / GENERATION — cached so this runs only once per session
# =============================================================================
@st.cache_data(show_spinner="Loading dataset...")
def get_dataset() -> pd.DataFrame:
    """Load the real housing.csv if present, otherwise generate a realistic
    synthetic California-housing-shaped dataset (and save it for reuse)."""

    if DATA_PATH.exists():                                      # use the real dataset if the user supplied one
        df = pd.read_csv(DATA_PATH)
    else:                                                          # otherwise, build a synthetic demo dataset
        rng = np.random.default_rng(RANDOM_STATE)                    # seeded -> reproducible
        n = 20_000                                                     # number of synthetic districts

        ocean_categories = np.array(["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"])
        ocean_probs = np.array([0.44, 0.32, 0.13, 0.10, 0.01])          # realistic-ish proportions
        ocean_proximity = rng.choice(ocean_categories, size=n, p=ocean_probs)

        latitude = rng.uniform(32.5, 42.0, size=n)                       # California's real latitude range
        longitude = rng.uniform(-124.3, -114.3, size=n)                   # California's real longitude range
        inland_mask = ocean_proximity == "INLAND"
        longitude[inland_mask] += rng.uniform(0.5, 3.0, size=inland_mask.sum())  # push inland points eastward

        median_income = np.clip(rng.lognormal(mean=1.1, sigma=0.55, size=n), 0.3, 15.0)  # right-skewed income
        housing_median_age = rng.integers(1, 53, size=n)
        households = rng.integers(50, 3000, size=n)
        population = (households * rng.uniform(2.0, 4.0, size=n)).astype(int)
        total_rooms = (households * rng.uniform(3.5, 7.5, size=n)).astype(int)
        total_bedrooms = (total_rooms * rng.uniform(0.15, 0.30, size=n)).astype(int)

        ocean_premium = pd.Series(ocean_proximity).map({                  # coastal price premium/discount
            "NEAR BAY": 60_000, "NEAR OCEAN": 55_000, "<1H OCEAN": 25_000,
            "ISLAND": 90_000, "INLAND": -40_000,
        }).to_numpy()

        noise = rng.normal(0, 25_000, size=n)
        median_house_value = (
            45_000
            + median_income * 40_000
            + ocean_premium
            - housing_median_age * 300
            + (total_rooms / households) * 4_000
            + noise
        )
        median_house_value = np.clip(median_house_value, 15_000, 500_001)  # matches real dataset's price cap

        df = pd.DataFrame({
            "longitude": longitude.round(2), "latitude": latitude.round(2),
            "housing_median_age": housing_median_age, "total_rooms": total_rooms,
            "total_bedrooms": total_bedrooms, "population": population,
            "households": households, "median_income": median_income.round(4),
            "median_house_value": median_house_value.round(0), "ocean_proximity": ocean_proximity,
        })
        df.to_csv(DATA_PATH, index=False)                                  # save so future runs reuse it instantly

    df = df.dropna(subset=RAW_NUMERIC_FEATURES + [TARGET]).copy()           # drop rows missing anything essential
    df["rooms_per_household"] = df["total_rooms"] / df["households"]          # engineered feature 1
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]         # engineered feature 2
    df["population_per_household"] = df["population"] / df["households"]       # engineered feature 3
    return df


# =============================================================================
# MODEL TRAINING — cached as a RESOURCE so it trains only once per server
# process, then every rerun / every user just reuses the same object in memory.
# =============================================================================
@st.cache_resource(show_spinner="Training the model — first run only, please wait...")
def get_model_and_metrics():
    """Load a previously-trained model+metrics from disk if available;
    otherwise train fresh, evaluate honestly, and save both to disk."""

    # Fast path: reuse a previous training run if its outputs already exist
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        pipeline = joblib.load(MODEL_PATH)
        metrics = json.loads(METRICS_PATH.read_text())
        return pipeline, metrics

    df = get_dataset()                                            # get the (real or synthetic) training data
    X = df[FEATURE_COLUMNS]                                         # inputs, in fixed column order
    y = df[TARGET]                                                    # target: price

    X_train, X_test, y_train, y_test = train_test_split(               # honest train/test split
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(transformers=[                     # bundle preprocessing INTO the pipeline
        ("numeric", StandardScaler(), ALL_NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X_train, y_train)                                       # train preprocessing + model together

    predictions = pipeline.predict(X_test)                                # evaluate on unseen data
    r2 = r2_score(y_test, predictions)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = mean_absolute_error(y_test, predictions)

    importance_result = permutation_importance(                            # real, model-agnostic importance
        pipeline, X_test, y_test, n_repeats=8, random_state=RANDOM_STATE, n_jobs=-1
    )
    importances = pd.Series(importance_result.importances_mean, index=FEATURE_COLUMNS).clip(lower=0)
    importances = (importances / importances.sum()).sort_values(ascending=False)

    metrics = {
        "r2_score": r2, "rmse": rmse, "mae": mae,
        "n_features": len(FEATURE_COLUMNS),
        "n_train_rows": int(len(X_train)), "n_test_rows": int(len(X_test)),
        "model_name": "HistGradientBoostingRegressor",
        "feature_importance": importances.to_dict(),
    }

    joblib.dump(pipeline, MODEL_PATH)                                       # persist for instant reuse next launch
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return pipeline, metrics


# =============================================================================
# SIDEBAR — 2 pages + a live model snapshot (always real, never placeholder)
# =============================================================================
def render_sidebar(metrics: dict) -> str:
    with st.sidebar:
        st.markdown("## 🏡 California Housing")
        st.caption("Price Predictor")

        nav_option = st.radio(
            "Navigate",
            ["🏠 Explore & Predict", "📈 Insights & About"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("#### Model snapshot")
        st.caption(f"**Model:** {metrics['model_name']}")
        st.caption(f"**R² score:** {metrics['r2_score']:.3f}")
        st.caption(f"**Features:** {metrics['n_features']}")
        st.caption(f"**Trained on:** {metrics['n_train_rows']:,} rows")

        st.markdown("---")
        st.caption("Built with Streamlit + scikit-learn")

    return nav_option


# =============================================================================
# PAGE 1 — "Explore & Predict"  (old Dashboard + Predictor, as inner tabs)
# =============================================================================
def page_explore_and_predict(df: pd.DataFrame, model):
    st.markdown('<p class="app-title">California Housing</p>', unsafe_allow_html=True)
    st.markdown('<p class="app-subtitle">Explore the data behind the model, then get a live price estimate.</p>', unsafe_allow_html=True)

    tab_explore, tab_predict = st.tabs(["📊 Explore", "🔮 Predict"])

    # ---------------------------------------------------------------- Explore
    with tab_explore:
        col1, col2, col3, col4 = st.columns(4)                          # headline stat cards only — no raw tables
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{df.shape[0]:,}</div>'
                         f'<div class="metric-label">Districts</div></div>', unsafe_allow_html=True)
        with col2:
            avg_price = df["median_house_value"].mean()
            st.markdown(f'<div class="metric-card"><div class="metric-value">${avg_price:,.0f}</div>'
                         f'<div class="metric-label">Average value</div></div>', unsafe_allow_html=True)
        with col3:
            avg_income = df["median_income"].mean() * 10_000
            st.markdown(f'<div class="metric-card"><div class="metric-value">${avg_income:,.0f}</div>'
                         f'<div class="metric-label">Average income</div></div>', unsafe_allow_html=True)
        with col4:
            coastal_share = (df["ocean_proximity"] != "INLAND").mean() * 100
            st.markdown(f'<div class="metric-card"><div class="metric-value">{coastal_share:.0f}%</div>'
                         f'<div class="metric-label">Near coast</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        section_header("Feature distribution")
        numerical_cols = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
        selected_col = st.selectbox("Choose a feature", numerical_cols, index=numerical_cols.index("median_income"))
        fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Distribution of {selected_col}", "Spread"))
        fig.add_trace(go.Histogram(x=df[selected_col], nbinsx=40, marker_color="#1D6F8C", opacity=0.85), row=1, col=1)
        fig.add_trace(go.Box(y=df[selected_col], marker_color="#C99A3E", boxmean="sd"), row=1, col=2)
        fig.update_layout(height=380, showlegend=False, template="plotly_white",
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        section_header("Where the districts are")
        fig_map = px.scatter_mapbox(
            df, lat="latitude", lon="longitude", color="median_house_value", size="population",
            color_continuous_scale="Viridis", size_max=14, zoom=4.5, height=480,
        )
        fig_map.update_layout(mapbox_style="carto-positron", mapbox_center={"lat": 36.8, "lon": -119.5},
                               margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig_map, use_container_width=True)

    # ---------------------------------------------------------------- Predict
    with tab_predict:
        if model is None:                                                # graceful fallback, should not normally happen
            st.warning("Model isn't loaded, so predictions are unavailable right now.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                section_header("Location & housing")
                longitude = st.number_input("Longitude", -124.5, -114.0, -119.5, 0.01, format="%.2f")
                latitude = st.number_input("Latitude", 32.0, 42.0, 36.5, 0.01, format="%.2f")
                housing_median_age = st.slider("Median home age (years)", 1, 52, 20)
                total_rooms = st.number_input("Total rooms in district", 1, 40_000, 2_500, 100)
                total_bedrooms = st.number_input("Total bedrooms in district", 1, 10_000, 500, 50)

            with col2:
                section_header("Population & income")
                population = st.number_input("Population", 1, 40_000, 2_500, 100)
                households = st.number_input("Households", 1, 10_000, 800, 50)
                median_income = st.slider("Median income (tens of $1,000s)", 0.0, 15.0, 5.0, 0.1)
                ocean_proximity = st.selectbox("Ocean proximity", ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"])

                rooms_per_household = total_rooms / households if households else 0
                bedrooms_per_room = total_bedrooms / total_rooms if total_rooms else 0
                population_per_household = population / households if households else 0

                st.markdown("<br>", unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Rooms/household", f"{rooms_per_household:.2f}")
                m2.metric("Bedrooms/room", f"{bedrooms_per_room:.3f}")
                m3.metric("People/household", f"{population_per_household:.2f}")

            st.markdown("<br>", unsafe_allow_html=True)
            _, mid, _ = st.columns([1, 1.2, 1])
            with mid:
                predict_clicked = st.button("🔮 Predict house value", use_container_width=True)

            if predict_clicked:
                input_row = pd.DataFrame([{                                  # exact columns/order the model expects
                    "longitude": longitude, "latitude": latitude,
                    "housing_median_age": housing_median_age, "total_rooms": total_rooms,
                    "total_bedrooms": total_bedrooms, "population": population,
                    "households": households, "median_income": median_income,
                    "rooms_per_household": rooms_per_household, "bedrooms_per_room": bedrooms_per_room,
                    "population_per_household": population_per_household, "ocean_proximity": ocean_proximity,
                }])[FEATURE_COLUMNS]

                try:
                    prediction = model.predict(input_row)[0]                   # run the real trained pipeline
                    st.markdown("<br>", unsafe_allow_html=True)
                    _, mid2, _ = st.columns([1, 2, 1])
                    with mid2:
                        st.markdown(f"""
                            <div class="prediction-banner">
                                <div style="opacity:0.85;">Estimated median house value</div>
                                <div class="value">${prediction:,.0f}</div>
                                <div style="opacity:0.7; font-size:0.85rem;">HistGradientBoosting model prediction</div>
                            </div>
                        """, unsafe_allow_html=True)
                    st.markdown('<div class="note-box">ℹ️ This is a statistical estimate from historical data, '
                                'not an appraisal — real prices depend on factors the model never sees.</div>',
                                unsafe_allow_html=True)
                except Exception as e:                                           # never let the app crash silently
                    st.error(f"❌ Prediction failed: {e}")
                    st.info("💡 Double-check the inputs above and try again.")


# =============================================================================
# PAGE 2 — "Insights & About"  (old Analysis + About, as inner tabs)
# =============================================================================
def page_insights_and_about(metrics: dict):
    st.markdown('<p class="app-title">Insights</p>', unsafe_allow_html=True)
    st.markdown('<p class="app-subtitle">How well the model performs, what drives it, and how the app works.</p>', unsafe_allow_html=True)

    tab_analysis, tab_about = st.tabs(["📈 Analysis", "ℹ️ About"])

    # --------------------------------------------------------------- Analysis
    with tab_analysis:
        section_header("Performance on held-out test data")
        c1, c2, c3, c4 = st.columns(4)
        for col, value, label in [
            (c1, f"{metrics['r2_score']:.3f}", "R² score"),
            (c2, f"${metrics['rmse']:,.0f}", "RMSE"),
            (c3, f"${metrics['mae']:,.0f}", "MAE"),
        ]:
            col.markdown(f'<div class="metric-card"><div class="metric-value">{value}</div>'
                          f'<div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        section_header("Feature importance")
        st.caption("Computed by permutation importance on the test set — how much accuracy drops "
                   "when a feature's values are shuffled. Bigger drop = more important feature.")

        importance_df = (
            pd.Series(metrics["feature_importance"], name="Importance")
            .sort_values(ascending=True)
            .reset_index()
            .rename(columns={"index": "Feature"})
        )
        fig = px.bar(importance_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale=["#DDE4EC", "#1D6F8C"], height=440)
        fig.update_layout(template="plotly_white", showlegend=False, coloraxis_showscale=False,
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        section_header("What each feature means")
        ranked_features = importance_df.sort_values("Importance", ascending=False)["Feature"].tolist()
        for feature in ranked_features:
            st.markdown(f'<div class="feature-row"><b>{feature}</b> — {FEATURE_DESCRIPTIONS.get(feature, "")}</div>',
                        unsafe_allow_html=True)

    # ------------------------------------------------------------------ About
    with tab_about:
        st.markdown(f"""
            <div style="background:#FFFFFF; padding:2rem; border-radius:12px; border:1px solid #DDE4EC;">
                <p style="font-size:1.05rem; color:#33475B;">
                    This app predicts the median house value for a California district
                    from housing, population, and location data, using a model trained
                    with scikit-learn — right inside the app, no separate setup step.
                </p>
                <hr style="margin:1.5rem 0; border-color:#DDE4EC;">
                <h4 style="color:#16263B;">Model details</h4>
                <ul style="color:#33475B; line-height:1.9;">
                    <li><b>Algorithm:</b> HistGradientBoosting Regressor</li>
                    <li><b>Features used:</b> {metrics['n_features']}</li>
                    <li><b>Test-set R²:</b> {metrics['r2_score']:.3f}</li>
                </ul>
                <hr style="margin:1.5rem 0; border-color:#DDE4EC;">
                <h4 style="color:#16263B;">How to use it</h4>
                <ol style="color:#33475B; line-height:1.9;">
                    <li><b>Explore & Predict</b> — browse the data, then enter district details for a live estimate.</li>
                    <li><b>Insights & About</b> — see real accuracy metrics, feature importance, and this page.</li>
                </ol>
            </div>
        """, unsafe_allow_html=True)


# =============================================================================
# MAIN — wires everything together
# =============================================================================
def main():
    df = get_dataset()                                          # load or generate the dataset (cached)
    model, metrics = get_model_and_metrics()                       # train (once) or load the pipeline + metrics (cached)

    nav_option = render_sidebar(metrics)                            # draw sidebar, get the chosen page

    if nav_option == "🏠 Explore & Predict":
        page_explore_and_predict(df, model)
    else:
        page_insights_and_about(metrics)

    st.markdown('<div class="app-footer">🏡 California Housing Price Predictor · Built with Streamlit & scikit-learn</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
