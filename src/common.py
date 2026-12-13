"""Shared definitions for the Airbnb price-prediction scripts.

Why this module exists
----------------------
Scripts 05, 07, 09 and 10 each kept their own copy of the feature lists, the
model pipeline and the error metrics. Copies drift apart, and once they differ
two experiments are no longer comparable. Everything that must be identical
across experiments now lives here, once:

* project paths and the city -> currency mapping
* the six feature groups, and the final feature set chosen from the ablation
* loading and validating a city's model-ready file
* the host-grouped train/test split
* the model pipelines (preprocessing + estimator, always fitted on training rows only)
* the error metrics and the ordinary/extreme population split

Importing this module does not read or write any files.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CITY_DIR = PROCESSED_DIR / "by_city"
MODEL_READY_DIR = PROCESSED_DIR / "model_ready_by_city"
REPORT_DIR = ROOT / "outputs" / "reports"
FIGURE_DIR = ROOT / "outputs" / "figures"
MODEL_DIR = ROOT / "models"

# ---------------------------------------------------------------------------
# Cities and currencies (prices are never converted; each city keeps its own)
# ---------------------------------------------------------------------------
CITY_CURRENCY = {
    "Bangkok": "THB",
    "Cape Town": "ZAR",
    "Hong Kong": "HKD",
    "Istanbul": "TRY",
    "Mexico City": "MXN",
    "New York": "USD",
    "Paris": "EUR",
    "Rio de Janeiro": "BRL",
    "Rome": "EUR",
    "Sydney": "AUD",
}
CITIES = list(CITY_CURRENCY)


def city_slug(city: str) -> str:
    """'Rio de Janeiro' -> 'rio_de_janeiro' (used in file names)."""
    return re.sub(r"[^a-z0-9]+", "_", city.strip().lower()).strip("_")


def resolve_cities(argument: str) -> list[str]:
    """Turn a --city command-line value into a list of city names.

    Accepts 'all', or a city name in any letter case ('new york', 'New York').
    """
    if argument.strip().lower() == "all":
        return list(CITIES)
    by_slug = {city_slug(city): city for city in CITIES}
    slug = city_slug(argument)
    if slug not in by_slug:
        raise ValueError(f"Unknown city '{argument}'. Choose one of: {', '.join(CITIES)} or 'all'.")
    return [by_slug[slug]]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
# Raw amenity text (lower case) -> engineered 0/1 column. Used by script 05.
AMENITY_FEATURES = {
    "has_wifi": "wifi",
    "has_kitchen": "kitchen",
    "has_air_conditioning": "air conditioning",
    "has_pool": "pool",
    "has_free_parking": "free parking on premises",
    "has_washer": "washer",
    "has_dedicated_workspace": "dedicated workspace",
    "has_elevator": "elevator",
}

# The six feature groups studied in the ablation (script 11).
FEATURE_GROUPS: dict[str, list[str]] = {
    "property": ["property_type", "room_type", "accommodates", "bedrooms"],
    "location": ["neighbourhood", "latitude", "longitude"],
    "booking": ["minimum_nights", "maximum_nights", "instant_bookable"],
    "amenities": ["amenity_count", *AMENITY_FEATURES],
    "host": [
        "host_response_time", "host_is_superhost", "host_has_profile_pic",
        "host_identity_verified", "host_response_rate", "host_acceptance_rate",
        "host_total_listings_count",
    ],
    "reviews": [
        "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
        "review_scores_checkin", "review_scores_communication", "review_scores_location",
    ],
}
GROUP_NAMES = list(FEATURE_GROUPS)

# Canonical column order. Scripts 09 and 10 used exactly this order, and the Random
# Forest samples columns by position, so keeping the order lets the new scripts
# reproduce their results to the last decimal.
NUMERIC_ORDER = [
    "latitude", "longitude", "accommodates", "bedrooms", "minimum_nights",
    "maximum_nights", "amenity_count", *AMENITY_FEATURES,
    "host_response_rate", "host_acceptance_rate", "host_total_listings_count",
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location",
]
CATEGORICAL_ORDER = [
    "neighbourhood", "property_type", "room_type", "instant_bookable",
    "host_response_time", "host_is_superhost", "host_has_profile_pic",
    "host_identity_verified",
]

CORE_GROUPS = ["property", "location", "booking", "amenities"]
ENHANCED_GROUPS = CORE_GROUPS + ["host", "reviews"]

# FINAL FEATURE SET, decided from the feature ablation (script 11). Rule, fixed before
# the results were seen: keep a group if removing it raises MAE on average and in most
# splits; review scores must also help the listings that actually have scores.
#   Bangkok, 5 splits, drop-one (overall MAE increase when removed, splits where it rose):
#     property +13.1% (5/5), location +1.6% (5/5), booking +1.3% (5/5),
#     amenities +1.9% (5/5), host +1.3% (5/5), reviews +0.5% (4/5)
#   Ten cities, 3 splits each: removing the group raised mean MAE in
#     property 10/10, location 10/10, amenities 9/10, host 8/10, reviews 7/10, booking 6/10
#   Review scores lowered MAE on reviewed listings in all 10 cities and had no consistent
#   effect on unreviewed ones (the model then relies on the other groups).
# All six groups pass, so all are kept. Booking is the weakest (small, mixed across
# cities) but is always known when a listing is created. Istanbul's negative averages for
# amenities/host come from one split in which a single ~1,000-listing host sat in the
# test set (see README, "Limitations").
FINAL_FEATURE_GROUPS = ["property", "location", "booking", "amenities", "host", "reviews"]


def split_columns(groups: list[str]) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) columns for some feature groups, in canonical order."""
    unknown = sorted(set(groups) - set(FEATURE_GROUPS))
    if unknown:
        raise ValueError(f"Unknown feature group(s): {unknown}")
    selected = {column for group in groups for column in FEATURE_GROUPS[group]}
    numeric = [column for column in NUMERIC_ORDER if column in selected]
    categorical = [column for column in CATEGORICAL_ORDER if column in selected]
    return numeric, categorical


CORE_NUMERIC, CORE_CATEGORICAL = split_columns(CORE_GROUPS)
ENHANCED_NUMERIC, ENHANCED_CATEGORICAL = split_columns(ENHANCED_GROUPS)
FINAL_NUMERIC, FINAL_CATEGORICAL = split_columns(FINAL_FEATURE_GROUPS)
ALL_FEATURES = ENHANCED_NUMERIC + ENHANCED_CATEGORICAL

METADATA_COLUMNS = ["listing_id", "host_id", "city", "currency", "price"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_city_features(city: str) -> pd.DataFrame:
    """Load one city's model-ready file (written by script 05) and validate it."""
    path = MODEL_READY_DIR / f"{city_slug(city)}_model_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/05_prepare_model_features.py first.")
    data = pd.read_csv(path, low_memory=False)

    missing = sorted(set(METADATA_COLUMNS + ALL_FEATURES) - set(data.columns))
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    data["price"] = pd.to_numeric(data["price"], errors="coerce")
    if data["price"].isna().any() or (data["price"] <= 0).any():
        raise ValueError(f"{path.name}: prices must be present and positive. Re-run scripts 03-05.")
    if data["host_id"].isna().any():
        raise ValueError(f"{path.name}: missing host_id values make a host-grouped split impossible.")
    if data["listing_id"].isna().any() or data["listing_id"].duplicated().any():
        raise ValueError(f"{path.name}: listing_id must be present and unique.")
    if data["city"].nunique() != 1:
        raise ValueError(f"{path.name} should contain exactly one city.")
    return data


# ---------------------------------------------------------------------------
# Host-grouped split
# ---------------------------------------------------------------------------
# The final evaluation (script 12) uses a seed that none of the experiments in
# scripts 09-11 used (they used 100-104), so no decision was tuned on this split.
FINAL_SPLIT_SEED = 2026
FINAL_TEST_SIZE = 0.20


def host_grouped_split(data: pd.DataFrame, test_size: float = 0.20, seed: int = 100
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Row positions for train and test, keeping every host's listings on one side.

    Seeds 100, 101, ... reproduce the splits of scripts 09, 10 and 11.
    """
    groups = data["host_id"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(data, groups=groups))
    if set(groups[train_idx]) & set(groups[test_idx]):
        raise RuntimeError("Host leakage: a host appears in both train and test.")
    return train_idx, test_idx


# ---------------------------------------------------------------------------
# Model pipelines
# ---------------------------------------------------------------------------
# Count-like inputs with long right tails. maximum_nights contains placeholder values
# up to 2,147,483,647 nights, which would swamp a linear model. They are log-transformed
# for the LINEAR model only: tree models split on thresholds, so they are unaffected.
SKEWED_COUNT_COLUMNS = [
    "accommodates", "bedrooms", "minimum_nights", "maximum_nights",
    "amenity_count", "host_total_listings_count",
]

# Pilot settings used by scripts 09-11 (deliberately light). Script 12 compares
# these with a larger forest.
RANDOM_FOREST_SETTINGS = dict(
    n_estimators=50, max_depth=18, min_samples_leaf=4, max_features=0.7,
    max_samples=0.8, random_state=42, n_jobs=-1,
)
HIST_GRADIENT_BOOSTING_SETTINGS = dict(
    learning_rate=0.05, max_iter=500, max_leaf_nodes=31, min_samples_leaf=20,
    l2_regularization=1.0, early_stopping=False, random_state=42,
)
RIDGE_SETTINGS = dict(alpha=1.0)


def log1p_non_negative(values):
    """log(1 + x) after clipping at zero (named function so saved models can be loaded)."""
    return np.log1p(np.clip(values, 0, None))


def make_one_hot_encoder(dense: bool = False) -> OneHotEncoder:
    """Categories seen in fewer than 10 training listings are pooled into one
    'infrequent' column, and categories never seen in training do not crash predict()."""
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                         sparse_output=not dense)


def build_preprocessor(numeric: list[str], categorical: list[str], kind: str) -> ColumnTransformer:
    """Imputation and encoding. Lives inside the model, so it only ever learns from training rows.

    Missing numbers -> training median plus a 0/1 'was missing' column.
    Missing categories -> their own '__MISSING__' category.
    """
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("onehot", make_one_hot_encoder(dense=kind != "random_forest")),
    ])
    if kind != "ridge":
        numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))])
        return ColumnTransformer([
            ("numeric", numeric_steps, numeric),
            ("categorical", categorical_steps, categorical),
        ])

    # Linear model: log the skewed counts, then put every number on the same scale.
    skewed = [column for column in numeric if column in SKEWED_COUNT_COLUMNS]
    other = [column for column in numeric if column not in SKEWED_COUNT_COLUMNS]
    skewed_steps = Pipeline([
        ("log", FunctionTransformer(log1p_non_negative, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    other_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("skewed_numeric", skewed_steps, skewed),
        ("numeric", other_steps, other),
        ("categorical", categorical_steps, categorical),
    ])


def build_model(kind: str, numeric: list[str], categorical: list[str], **settings
                ) -> TransformedTargetRegressor:
    """Preprocessing + estimator, trained on log(1 + price).

    The TransformedTargetRegressor wrapper converts predictions back to the local
    currency automatically, so model.predict() always returns prices.
    kind: 'random_forest', 'hist_gradient_boosting' or 'ridge'.
    """
    if kind == "random_forest":
        estimator = RandomForestRegressor(**{**RANDOM_FOREST_SETTINGS, **settings})
    elif kind == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(**{**HIST_GRADIENT_BOOSTING_SETTINGS, **settings})
    elif kind == "ridge":
        estimator = Ridge(**{**RIDGE_SETTINGS, **settings})
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical, kind)),
        ("model", estimator),
    ])
    # log1p and expm1 are exact inverses, so the inverse check is switched off.
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p,
                                      inverse_func=np.expm1, check_inverse=False)


def predict_price(model, features: pd.DataFrame) -> np.ndarray:
    """Predicted prices in local currency; never below zero."""
    return np.maximum(np.asarray(model.predict(features), dtype=float), 0.0)


def build_input_profile(train: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict:
    """Describe the training inputs so the inference script can validate new listings.

    For each numeric feature: the training minimum and maximum, and whether it was ever
    missing. For each categorical feature: the categories seen in training.
    """
    profile: dict = {"numeric": {}, "categorical": {}}
    for column in numeric:
        values = pd.to_numeric(train[column], errors="coerce")
        profile["numeric"][column] = {
            "min": float(values.min()), "max": float(values.max()),
            "missing_allowed": bool(values.isna().any()),
        }
    for column in categorical:
        values = train[column]
        profile["categorical"][column] = {
            "categories": sorted(str(v) for v in values.dropna().unique()),
            "missing_allowed": bool(values.isna().any()),
        }
    return profile


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
POPULATIONS = ["overall", "ordinary", "extreme"]


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Several views of error, because each metric hides something different.

    MAE, RMSE and R-squared follow the assignment. MdAPE (median absolute percentage
    error) and the median predicted/actual ratio are not dominated by a few huge prices,
    and they show the direction of error (ratio below 1 = the model predicts too low).
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.maximum(np.asarray(predicted, dtype=float), 0.0)
    if len(actual) == 0:
        return {"n": 0}
    abs_error = np.abs(predicted - actual)
    return {
        "n": int(len(actual)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else np.nan,
        "median_abs_error": float(np.median(abs_error)),
        "mdape_pct": float(np.median(abs_error / actual) * 100),
        "median_pred_to_actual": float(np.median(predicted / actual)),
    }


def score_populations(actual: np.ndarray, predicted: np.ndarray, p99_threshold: float
                      ) -> dict[str, dict[str, float]]:
    """Score all test listings, then the 'ordinary' (<= training P99) and 'extreme' (> P99) parts.

    The threshold must come from the TRAINING prices so the test set never defines it.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ordinary = actual <= p99_threshold
    scores = {"overall": error_metrics(actual, predicted),
              "ordinary": error_metrics(actual[ordinary], predicted[ordinary])}
    if (~ordinary).sum() >= 2:
        scores["extreme"] = error_metrics(actual[~ordinary], predicted[~ordinary])
    return scores
