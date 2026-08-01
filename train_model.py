# =============================================================================
# train_model.py — California Housing: data prep + model training
# =============================================================================
#
# WHAT THIS FILE DOES (run this ONCE, before app.py):
#   1. Looks for "housing.csv" in this folder.
#      - If you already have the real dataset (the classic Kaggle /
#        Hands-On-ML "California Housing Prices" file with columns like
#        longitude, latitude, median_income, ocean_proximity, etc.) just
#        place it next to this script and it will be used as-is.
#      - If no housing.csv is found, this script GENERATES a synthetic
#        demo dataset with the same columns/structure, purely so the app
#        has something real to train and run on. Swap in the real file
#        any time and simply re-run this script.
#   2. Engineers 3 extra features (rooms/household, bedrooms/room,
#      population/household) — the same ones the app lets users see live.
#   3. Builds an sklearn Pipeline: preprocessing (scaling + one-hot
#      encoding) -> HistGradientBoostingRegressor.
#   4. Evaluates the model on a held-out test set (R², RMSE, MAE).
#   5. Computes REAL permutation feature importance (not guessed numbers).
#   6. Saves 3 artifacts that app.py reads at runtime:
#        - housing.csv                    (the dataset)
#        - california_housing_model.joblib (the trained pipeline)
#        - metrics.json                   (real metrics + importances)
#
# HOW TO RUN:
#   python train_model.py
# =============================================================================

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------
import json                                            # to save metrics/importances as JSON
from pathlib import Path                                # clean, OS-independent file paths

import joblib                                            # to save/load the trained pipeline
import numpy as np                                        # numeric arrays + random data generation
import pandas as pd                                        # dataframes

from sklearn.compose import ColumnTransformer                 # applies different preprocessing per column type
from sklearn.ensemble import HistGradientBoostingRegressor       # the regression model itself
from sklearn.inspection import permutation_importance             # honest, model-agnostic feature importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # evaluation metrics
from sklearn.model_selection import train_test_split                # split data into train/test
from sklearn.pipeline import Pipeline                                # chains preprocessing + model together
from sklearn.preprocessing import OneHotEncoder, StandardScaler         # feature encoders/scalers

# -----------------------------------------------------------------------------
# CONSTANTS / FILE PATHS
# -----------------------------------------------------------------------------
DATA_PATH = Path("housing.csv")                          # where the dataset lives / will be written
MODEL_PATH = Path("california_housing_model.joblib")     # where the trained pipeline is saved
METRICS_PATH = Path("metrics.json")                       # where real metrics + importances are saved
RANDOM_STATE = 42                                          # fixed seed -> reproducible results

# The raw columns the app collects from the user (before feature engineering)
RAW_NUMERIC_FEATURES = [
    "longitude", "latitude", "housing_median_age",
    "total_rooms", "total_bedrooms", "population",
    "households", "median_income",
]
CATEGORICAL_FEATURES = ["ocean_proximity"]                # the one categorical column in the dataset
ENGINEERED_FEATURES = [                                     # ratios computed FROM the raw columns
    "rooms_per_household", "bedrooms_per_room", "population_per_household",
]
TARGET = "median_house_value"                              # what we are predicting

# All feature columns the model pipeline expects, in the exact order the app will supply them
ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES
FEATURE_COLUMNS = ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES


# -----------------------------------------------------------------------------
# STEP 1: LOAD REAL DATA, OR GENERATE A REALISTIC SYNTHETIC DATASET
# -----------------------------------------------------------------------------
def load_or_generate_data() -> pd.DataFrame:
    """Return a California-housing-shaped DataFrame, real if available, else synthetic demo data."""

    # If the user already dropped a real housing.csv next to this script, just use it
    if DATA_PATH.exists():
        print(f"Found existing {DATA_PATH} — loading it (real dataset).")
        return pd.read_csv(DATA_PATH)                     # read the real file straight into a DataFrame

    # Otherwise, build a synthetic dataset that mimics the real one closely enough to train/demo on
    print(f"No {DATA_PATH} found — generating a synthetic demo dataset instead.")
    rng = np.random.default_rng(RANDOM_STATE)               # a seeded random generator -> reproducible
    n = 20_000                                                # number of synthetic districts to create

    # Ocean proximity categories, sampled with roughly realistic proportions
    ocean_categories = np.array(["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"])
    ocean_probs = np.array([0.44, 0.32, 0.13, 0.10, 0.01])   # must sum to 1
    ocean_proximity = rng.choice(ocean_categories, size=n, p=ocean_probs)

    # Latitude/longitude roughly within California's real bounding box,
    # nudged so INLAND districts sit further east (more negative -> less negative longitude)
    latitude = rng.uniform(32.5, 42.0, size=n)
    longitude = rng.uniform(-124.3, -114.3, size=n)
    inland_mask = ocean_proximity == "INLAND"
    longitude[inland_mask] += rng.uniform(0.5, 3.0, size=inland_mask.sum())  # push inland points eastward

    # Median income (in tens of thousands of $), right-skewed like the real feature
    median_income = np.clip(rng.lognormal(mean=1.1, sigma=0.55, size=n), 0.3, 15.0)

    # Housing age, households, population, rooms — all roughly realistic ranges
    housing_median_age = rng.integers(1, 53, size=n)
    households = rng.integers(50, 3000, size=n)
    population = (households * rng.uniform(2.0, 4.0, size=n)).astype(int)
    total_rooms = (households * rng.uniform(3.5, 7.5, size=n)).astype(int)
    total_bedrooms = (total_rooms * rng.uniform(0.15, 0.30, size=n)).astype(int)

    # Ocean-proximity price premium/discount (near ocean/bay = pricier, inland = cheaper)
    ocean_premium = pd.Series(ocean_proximity).map({
        "NEAR BAY": 60_000, "NEAR OCEAN": 55_000, "<1H OCEAN": 25_000,
        "ISLAND": 90_000, "INLAND": -40_000,
    }).to_numpy()

    # Build the target price as a plausible function of the drivers above + noise, then clip to a realistic range
    noise = rng.normal(0, 25_000, size=n)
    median_house_value = (
        45_000
        + median_income * 40_000              # income is the strongest real-world driver
        + ocean_premium
        - housing_median_age * 300             # slightly older housing -> slightly lower value
        + (total_rooms / households) * 4_000   # more rooms per household -> higher value
        + noise
    )
    median_house_value = np.clip(median_house_value, 15_000, 500_001)  # matches real dataset's cap

    # Assemble everything into a single DataFrame with the same column names as the real dataset
    df = pd.DataFrame({
        "longitude": longitude.round(2),
        "latitude": latitude.round(2),
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income.round(4),
        "median_house_value": median_house_value.round(0),
        "ocean_proximity": ocean_proximity,
    })

    df.to_csv(DATA_PATH, index=False)                      # save it so future runs (and the app) can reuse it
    print(f"Synthetic dataset saved to {DATA_PATH} ({len(df):,} rows).")
    return df


# -----------------------------------------------------------------------------
# STEP 2: FEATURE ENGINEERING
# -----------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 3 engineered ratio features the app also computes live for user input."""
    df = df.copy()                                          # avoid mutating the caller's DataFrame
    df = df.dropna(subset=RAW_NUMERIC_FEATURES + [TARGET])   # drop rows missing anything essential
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df


# -----------------------------------------------------------------------------
# STEP 3: BUILD THE PREPROCESSING + MODEL PIPELINE
# -----------------------------------------------------------------------------
def build_pipeline() -> Pipeline:
    """A single Pipeline object that scales numeric columns, one-hot-encodes the
    categorical column, and feeds everything into a gradient boosting regressor.
    Bundling preprocessing INTO the pipeline means the saved .joblib file is
    self-contained — the app never has to remember how to preprocess by hand."""

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", StandardScaler(), ALL_NUMERIC_FEATURES),          # scale all numeric columns
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),  # encode ocean_proximity
    ])

    model = HistGradientBoostingRegressor(random_state=RANDOM_STATE)   # fast, strong tabular regressor

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),                        # step 1: transform raw features
        ("regressor", model),                                   # step 2: predict on transformed features
    ])
    return pipeline


# -----------------------------------------------------------------------------
# STEP 4: TRAIN, EVALUATE, AND SAVE EVERYTHING
# -----------------------------------------------------------------------------
def main():
    df = load_or_generate_data()                              # get raw data (real or synthetic)
    df = engineer_features(df)                                 # add ratio features + drop bad rows

    X = df[FEATURE_COLUMNS]                                    # inputs: every feature column, in fixed order
    y = df[TARGET]                                              # output: the price we want to predict

    # Split into training and test sets so evaluation numbers are honest (not memorized)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()                                # get the untrained preprocessing+model pipeline
    print("Training HistGradientBoostingRegressor ...")
    pipeline.fit(X_train, y_train)                             # fit preprocessing + model on training data only

    # ---- Evaluate on the held-out test set ----
    predictions = pipeline.predict(X_test)                     # predict on unseen data
    r2 = r2_score(y_test, predictions)                          # how much variance the model explains (0-1)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))  # error in the same $ units as price
    mae = mean_absolute_error(y_test, predictions)               # average absolute $ error

    print(f"R^2:  {r2:.4f}")
    print(f"RMSE: ${rmse:,.0f}")
    print(f"MAE:  ${mae:,.0f}")

    # ---- Real feature importance (model-agnostic, computed by shuffling each column) ----
    print("Computing permutation importance (this reflects the ACTUAL trained model) ...")
    importance_result = permutation_importance(
        pipeline, X_test, y_test,
        n_repeats=8, random_state=RANDOM_STATE, n_jobs=-1
    )
    importances = pd.Series(importance_result.importances_mean, index=FEATURE_COLUMNS)
    importances = importances.clip(lower=0)                     # negative "importance" just means noise -> floor at 0
    importances = (importances / importances.sum()).sort_values(ascending=False)  # normalize to sum to 1

    # ---- Save the trained pipeline so app.py can load it instantly ----
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # ---- Save real metrics + importances so app.py never has to hardcode numbers ----
    metrics = {
        "r2_score": r2,
        "rmse": rmse,
        "mae": mae,
        "n_features": len(FEATURE_COLUMNS),
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "model_name": "HistGradientBoostingRegressor",
        "feature_importance": importances.to_dict(),             # {feature_name: importance_share}
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Metrics saved to {METRICS_PATH}")
    print("\nAll done — you can now run:  streamlit run app.py")


if __name__ == "__main__":
    main()