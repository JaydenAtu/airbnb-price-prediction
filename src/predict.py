"""Predict advertised listing prices with a saved city model (inference prototype).
Usage, from the Project_1 folder, after script 12 has saved the models:

    python src/predict.py --city Bangkok --demo
        Predicts five listings from the city's held-out test hosts, next to their
        actual advertised prices, and shows one invalid listing being rejected.

    python src/predict.py --city Bangkok --input my_listings.csv --output predictions.csv
        Validates every row of my_listings.csv and predicts the valid ones.

Input: one row per listing with the columns named in the model's metadata file
(models/<city>_price_model.json: numeric_features + categorical_features). An optional
listing_id column is copied to the output. Prices come out in the city's local currency.

In Python:
    from predict import load_city_model, predict_listings
    model, metadata = load_city_model("Bangkok")
    result = predict_listings(my_dataframe, model, metadata)

INPUT VALIDATION
  A row is REJECTED (no prediction) when:
    * a value is missing that the model never saw missing in training (e.g. room_type)
    * a number cannot be read, or is impossible (guests below 1, negative bedrooms,
      minimum nights below 1, rates outside 0-1, amenity flags other than 0/1,
      fewer amenities in total than amenity flags set)
    * the coordinates fall outside the city's training area (plus a ~5 km margin)
    * room_type or a yes/no host field has a value never seen in training
  A row gets a WARNING (the prediction is still made) when:
    * a number lies outside the range seen in training (trees cannot extrapolate,
      so the prediction is capped at what similar training listings cost)
    * the neighbourhood or property type never appeared in training (the model
      treats it as a rare category)

The model estimates ADVERTISED prices from the dataset snapshot. It is not a pricing
recommendation and says nothing about occupancy, bookings or revenue.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from common import (AMENITY_FEATURES, MODEL_DIR, REPORT_DIR, city_slug, load_city_features,
                    predict_price, resolve_cities)

# Physically valid ranges (min, max); None means no bound on that side.
VALID_RANGES = {
    "accommodates": (1, None),
    "bedrooms": (0, None),
    "minimum_nights": (1, None),
    "maximum_nights": (1, None),
    "amenity_count": (0, None),
    "host_response_rate": (0, 1),
    "host_acceptance_rate": (0, 1),
    "host_total_listings_count": (0, None),
    "review_scores_rating": (0, 100),
    "review_scores_accuracy": (0, 10),
    "review_scores_cleanliness": (0, 10),
    "review_scores_checkin": (0, 10),
    "review_scores_communication": (0, 10),
    "review_scores_location": (0, 10),
    "latitude": (-90, 90),
    "longitude": (-180, 180),
}
BINARY_COLUMNS = list(AMENITY_FEATURES)
# Unknown values in these columns are rejected; neighbourhood/property_type only warn.
STRICT_CATEGORIES = ["room_type", "instant_bookable", "host_response_time",
                     "host_is_superhost", "host_has_profile_pic", "host_identity_verified"]
COORDINATE_MARGIN_DEGREES = 0.05     # about 5 km


def load_city_model(city: str, model_dir: Path = MODEL_DIR):
    """Load a saved model and its metadata (written by script 12)."""
    slug = city_slug(resolve_cities(city)[0])
    model_path = model_dir / f"{slug}_price_model.joblib"
    metadata_path = model_dir / f"{slug}_price_model.json"
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"No saved model for {city} in {model_dir}. "
                                "Run src/12_train_final_models.py first.")
    return joblib.load(model_path), json.loads(metadata_path.read_text(encoding="utf-8"))


def validate_listings(listings: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Check every row against the rules above.

    Returns a copy with numeric columns converted to numbers plus two extra columns:
    'status' (ok / warning / rejected) and 'messages' (the reasons).
    Raises ValueError if a required column is missing altogether.
    """
    numeric, categorical = metadata["numeric_features"], metadata["categorical_features"]
    missing_columns = [column for column in numeric + categorical if column not in listings.columns]
    if missing_columns:
        raise ValueError(f"Input is missing required columns: {missing_columns}")

    frame = listings.reset_index(drop=True).copy()
    profile = metadata["input_profile"]
    errors: list[list[str]] = [[] for _ in range(len(frame))]
    warnings: list[list[str]] = [[] for _ in range(len(frame))]

    def flag(mask, store, message: str) -> None:
        for position in np.flatnonzero(np.asarray(mask, dtype=bool)):
            store[position].append(message)

    for column in numeric:
        raw = frame[column]
        values = pd.to_numeric(raw, errors="coerce")
        flag(raw.notna() & values.isna(), errors, f"{column} is not a number")
        if not profile["numeric"][column]["missing_allowed"]:
            flag(raw.isna(), errors, f"{column} is required")
        low, high = VALID_RANGES.get(column, (None, None))
        impossible = pd.Series(False, index=frame.index)
        if low is not None:
            flag(values < low, errors, f"{column} must be at least {low}")
            impossible |= values < low
        if high is not None:
            flag(values > high, errors, f"{column} must be at most {high}")
            impossible |= values > high
        if column in BINARY_COLUMNS:
            flag(values.notna() & ~values.isin([0, 1]), errors, f"{column} must be 0 or 1")
        seen = profile["numeric"][column]
        if column in ("latitude", "longitude"):
            outside = ((values < seen["min"] - COORDINATE_MARGIN_DEGREES)
                       | (values > seen["max"] + COORDINATE_MARGIN_DEGREES))
            flag(outside, errors, f"{column} is outside {metadata['city']}")
        else:   # possible but unusual: predict, with a warning (already-rejected values skipped)
            flag(((values < seen["min"]) | (values > seen["max"])) & ~impossible, warnings,
                 f"{column} is outside the training range {seen['min']:g}-{seen['max']:g}")
        frame[column] = values

    flags_present = [column for column in BINARY_COLUMNS if column in numeric]
    if "amenity_count" in numeric and flags_present:
        flag(frame["amenity_count"] < frame[flags_present].sum(axis=1), errors,
             "amenity_count is smaller than the number of amenity flags set")

    for column in categorical:
        raw = frame[column]
        known = set(profile["categorical"][column]["categories"])
        text = raw.astype("string").str.strip()
        unknown = raw.notna() & ~text.isin(known)
        if not profile["categorical"][column]["missing_allowed"]:
            flag(raw.isna(), errors, f"{column} is required")
        if column in STRICT_CATEGORIES:
            allowed = ", ".join(sorted(known))
            flag(unknown, errors, f"{column} must be one of: {allowed}")
        else:
            flag(unknown, warnings, f"{column} was not seen in training (treated as rare)")
        # Plain Python strings with np.nan for gaps: the form the model was trained on.
        frame[column] = text.astype(object).where(raw.notna(), np.nan)

    frame["status"] = ["rejected" if e else "warning" if w else "ok"
                       for e, w in zip(errors, warnings)]
    frame["messages"] = ["; ".join(e + w) for e, w in zip(errors, warnings)]
    return frame


def predict_listings(listings: pd.DataFrame, model, metadata: dict) -> pd.DataFrame:
    """Validate the listings, then predict a price for every row that is not rejected."""
    checked = validate_listings(listings, metadata)
    columns = metadata["numeric_features"] + metadata["categorical_features"]
    usable = checked["status"] != "rejected"

    output = pd.DataFrame(index=checked.index)
    if "listing_id" in checked.columns:
        output["listing_id"] = checked["listing_id"]
    output["predicted_price"] = np.nan
    if usable.any():
        output.loc[usable, "predicted_price"] = np.round(
            predict_price(model, checked.loc[usable, columns]), 2)
    output["currency"] = metadata["currency"]
    output["status"] = checked["status"]
    output["messages"] = checked["messages"]
    return output


def demo(city: str) -> None:
    """Predict five held-out test listings and one deliberately invalid listing."""
    model, metadata = load_city_model(city)
    slug = city_slug(metadata["city"])
    test_file = REPORT_DIR / "final_models" / f"{slug}_test_predictions.csv"
    if not test_file.exists():
        raise FileNotFoundError(f"{test_file} not found. Run src/12_train_final_models.py first.")
    test_ids = pd.read_csv(test_file, usecols=["listing_id"])["listing_id"]
    data = load_city_features(metadata["city"])
    sample = data[data["listing_id"].isin(test_ids)].sample(5, random_state=1)

    columns = metadata["numeric_features"] + metadata["categorical_features"]
    listings = sample[["listing_id"] + columns].copy()
    invalid = listings.iloc[[0]].copy()
    invalid["listing_id"] = -1
    invalid["accommodates"] = 0
    invalid["latitude"] = invalid["latitude"] + 2.0      # about 220 km away
    invalid["room_type"] = "Castle"
    listings = pd.concat([listings, invalid], ignore_index=True)

    result = predict_listings(listings, model, metadata)
    result.insert(2, "actual_price", list(sample["price"]) + [np.nan])
    print(f"{metadata['city']} model ({metadata['model_type']}), prices in {metadata['currency']}")
    print(f"Test MAE {metadata['test_mae']:,.0f} | test MdAPE {metadata['test_mdape_pct']:.1f}% "
          f"| baseline MAE {metadata['baseline_test_mae']:,.0f}\n")
    with pd.option_context("display.max_colwidth", 90, "display.width", 200):
        print(result.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict advertised Airbnb prices for one city.")
    parser.add_argument("--city", required=True, help="City whose model to use, e.g. 'Bangkok'.")
    parser.add_argument("--input", type=Path, help="CSV file with one listing per row.")
    parser.add_argument("--output", type=Path, help="Where to write predictions (CSV).")
    parser.add_argument("--demo", action="store_true", help="Run on five held-out test listings.")
    args = parser.parse_args()

    if args.demo:
        demo(args.city)
        return
    if args.input is None:
        parser.error("give --input (and optionally --output), or use --demo")
    model, metadata = load_city_model(args.city)
    result = predict_listings(pd.read_csv(args.input, low_memory=False), model, metadata)
    counts = result["status"].value_counts().to_dict()
    print(f"{len(result)} listings: {counts}")
    if args.output:
        result.to_csv(args.output, index=False)
        print(f"Predictions written to {args.output}")
    else:
        print(result.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
