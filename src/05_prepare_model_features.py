"""Create feature-engineered, city-specific modelling files.

This script performs only row-wise feature engineering and feature selection.
It deliberately does NOT impute missing values, scale numeric variables,
encode categories, or split the data. Those operations must be fitted inside
scikit-learn pipelines using training data only.

The outputs preserve listing_id and host_id as metadata. Neither identifier is
an input feature; host_id will be used later only to create a host-grouped split.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any
import pandas as pd

# Cities, feature lists and amenity definitions are shared by every script (common.py).
from common import (AMENITY_FEATURES, CITY_CURRENCY, CORE_CATEGORICAL, CORE_NUMERIC,
                    ENHANCED_CATEGORICAL, ENHANCED_NUMERIC, METADATA_COLUMNS, ROOT,
                    CITY_DIR, MODEL_READY_DIR, REPORT_DIR, city_slug)

root = ROOT
input_directory = CITY_DIR
output_directory = MODEL_READY_DIR
reports_directory = REPORT_DIR
city_currency = CITY_CURRENCY

# Features available from the physical listing and its location/profile.
core_categorical = CORE_CATEGORICAL
core_numeric = CORE_NUMERIC

# Additional fields for an established listing with host and review history.
enhanced_categorical = [c for c in ENHANCED_CATEGORICAL if c not in CORE_CATEGORICAL]
enhanced_numeric = [c for c in ENHANCED_NUMERIC if c not in CORE_NUMERIC]

# The value score is deliberately excluded: its definition is explicitly
# relative to price, so it may encode information too close to the target.
excluded_fields = {
    "listing_id": "Identifier only and not a generalisable listing characteristic.",
    "host_id": "Identifier only and retained as a grouping key, never a predictor.",
    "name": "Free text which could be explored later with a separate NLP experiment.",
    "host_since": "No reliable listing snapshot date is supplied, so host tenure cannot be calculated defensibly.",
    "host_location": "Free-text host location which is inconsistent and not the listing's precise location.",
    "district": "Missing in approximately 86.8% of the overall dataset but neighbourhood and coordinates are retained instead.",
    "city": "Constant within each city-specific modelling dataset and retained as metadata only.",
    "currency": "Constant within each city-specific modelling dataset and retained as metadata only.",
    "price": "Prediction target, never an input feature.",
    "amenities": "Raw list is transformed into transparent count and amenity-indicator features.",
    "review_scores_value": "Excluded to reduce target leakage risk because the score is explicitly about perceived value relative to price.",
}

amenity_features = AMENITY_FEATURES
metadata_columns = METADATA_COLUMNS
slugify = city_slug

def parse_amenities(value: Any) -> set[str]:
    """Parse the dataset's JSON-list amenity field into normalised tokens."""
    if pd.isna(value):
        return set()
    parsed = json.loads(str(value))
    if not isinstance(parsed, list):
        raise ValueError("An amenities cell was valid JSON but was not a list.")
    return {str(item).strip().lower() for item in parsed if str(item).strip()}

def write_feature_decisions(path: Path) -> None:
    lines = [
        "AIRBNB PRICE MODEL - FEATURE SELECTION DECISIONS",
        "",
        "Prediction scenario:",
        "The models estimate the advertised price of an existing listing represented by the supplied dataset snapshot.",
        "The core feature set uses listing, location and amenity attributes. The enhanced set adds host-operation and",
        "review-history fields, so it applies when those historical signals are available.",
        "",
        "Core feature set:",
        "Categorical: " + ", ".join(core_categorical),
        "Numeric: " + ", ".join(core_numeric),
        "",
        "Enhanced feature additions:",
        "Categorical: " + ", ".join(enhanced_categorical),
        "Numeric: " + ", ".join(enhanced_numeric),
        "",
        "Amenity feature engineering:",
        "The JSON amenities list is converted into an amenity_count and eight selected binary indicators.",
        "These features provide a compact, interpretable representation without one-hot encoding thousands of raw amenity strings.",
        "",
        "Leakage and identifier controls:",
        "listing_id and host_id are never predictors. host_id is retained only to keep all listings from a host",
        "together when creating the main train/test split.",
        "review_scores_value is excluded because the data dictionary defines it as a rating of value relative to price.",
        "host_since is excluded because the listing-price observation date is not supplied; host tenure cannot be calculated.",
        "price is the target and is never included among predictors.",
        "",
        "Other exclusions:",
    ]
    for field, reason in excluded_fields.items():
        lines.append(f"{field}: {reason}")
    lines += [
        "",
        "Preprocessing rule:",
        "Missing-value imputation, category encoding, rare-category handling and scaling are not performed here.",
        "They must be implemented inside sklearn Pipeline/ColumnTransformer objects fitted on training data only.",
        "",
        "Final feature set:",
        "These are CANDIDATE features. Script 11 (feature ablation) decides which groups are",
        "kept; the result is FINAL_FEATURE_GROUPS in src/common.py.",
        "",
        "Evaluation design:",
        "The primary test split will be grouped by host_id, so no host appears in both training and test sets.",
        "A random listing-level split may be used as a secondary comparison, clearly labelled as a less stringent scenario.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")

def main() -> None:
    input_files = sorted(input_directory.glob("*_listings.csv"))
    output_directory.mkdir(parents=True, exist_ok=True)
    reports_directory.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    availability_rows: list[dict[str, Any]] = []
    amenity_rows: list[dict[str, Any]] = []

    for input_path in input_files:
        data = pd.read_csv(input_path, low_memory=False)
        required = set(metadata_columns + ["amenities"] + core_categorical + [
            "latitude", "longitude", "accommodates", "bedrooms", "minimum_nights",
            "maximum_nights"
        ] + enhanced_categorical + enhanced_numeric)
        missing_columns = sorted(required.difference(data.columns))
        if missing_columns:
            raise ValueError(
                f"{input_path.name} is missing expected columns: {', '.join(missing_columns)}"
            )

        cities = data["city"].dropna().unique().tolist()
        if len(cities) != 1:
            raise ValueError(f"{input_path.name} must contain exactly one city; found {cities}.")
        city = str(cities[0])
        if city not in city_currency:
            raise ValueError(f"No currency mapping is defined for city: {city}")

        data["price"] = pd.to_numeric(data["price"], errors="coerce")
        if data["price"].isna().any() or data["price"].le(0).any():
            raise ValueError(f"{input_path.name} contains missing or non-positive target prices.")
        if data["listing_id"].isna().any() or data["listing_id"].duplicated().any():
            raise ValueError(f"{input_path.name} contains missing or duplicate listing IDs.")
        if data["host_id"].isna().any():
            raise ValueError(
                f"{input_path.name} contains missing host_id values; investigate before grouped splitting."
            )

        expected_currency = city_currency[city]
        if data["currency"].notna().any() and not data["currency"].eq(expected_currency).all():
            raise ValueError(f"Currency metadata does not match {city} ({expected_currency}).")
        data["currency"] = expected_currency

        parsed_amenities = []
        parse_errors = 0
        for value in data["amenities"]:
            try:
                parsed_amenities.append(parse_amenities(value))
            except (json.JSONDecodeError, TypeError, ValueError):
                parse_errors += 1
                parsed_amenities.append(set())
        if parse_errors:
            raise ValueError(
                f"{input_path.name} has {parse_errors:,} malformed amenities cells. "
            )

        data["amenity_count"] = [len(items) for items in parsed_amenities]
        for feature_name, amenity_name in amenity_features.items():
            data[feature_name] = [int(amenity_name in items) for items in parsed_amenities]

        selected_features = (
            core_categorical + core_numeric + enhanced_categorical + enhanced_numeric
        )
        output_columns = metadata_columns + selected_features
        model_data = data[output_columns].copy()

        output_path = output_directory / f"{slugify(city)}_model_features.csv"
        model_data.to_csv(output_path, index=False)

        host_listing_counts = model_data.groupby("host_id").size()
        multi_listing_share = float(model_data["host_id"].map(host_listing_counts).gt(1).mean())

        summaries.append(
            {
                "city": city,
                "currency": expected_currency,
                "listing_count": int(len(model_data)),
                "unique_hosts": int(model_data["host_id"].nunique()),
                "listings_from_multi_listing_hosts_pct": round(multi_listing_share * 100, 2),
                "median_price_local": float(model_data["price"].median()),
                "amenity_count_median": float(model_data["amenity_count"].median()),
                "amenities_parse_errors": parse_errors,
                "output_file": str(output_path.relative_to(root)),
            }
        )

        for feature in selected_features:
            series = model_data[feature]
            availability_rows.append(
                {
                    "city": city,
                    "feature": feature,
                    "feature_group": (
                        "core" if feature in core_categorical + core_numeric else "enhanced"
                    ),
                    "data_type": str(series.dtype),
                    "missing_count": int(series.isna().sum()),
                    "missing_pct": round(float(series.isna().mean() * 100), 2),
                    "unique_values": int(series.nunique(dropna=True)),
                }
            )

        amenity_rows.append(
            {
                "city": city,
                "listing_count": len(model_data),
                "median_amenity_count": float(model_data["amenity_count"].median()),
                "mean_amenity_count": round(float(model_data["amenity_count"].mean()), 2),
                "wifi_pct": round(float(model_data["has_wifi"].mean() * 100), 2),
                "kitchen_pct": round(float(model_data["has_kitchen"].mean() * 100), 2),
                "air_conditioning_pct": round(float(model_data["has_air_conditioning"].mean() * 100), 2),
                "pool_pct": round(float(model_data["has_pool"].mean() * 100), 2),
                "free_parking_pct": round(float(model_data["has_free_parking"].mean() * 100), 2),
                "washer_pct": round(float(model_data["has_washer"].mean() * 100), 2),
                "workspace_pct": round(float(model_data["has_dedicated_workspace"].mean() * 100), 2),
                "elevator_pct": round(float(model_data["has_elevator"].mean() * 100), 2),
            }
        )

        print(
            f"{city:16s} {len(model_data):>8,} listings | {expected_currency} | "
            f"{model_data['host_id'].nunique():>7,} hosts | "
            f"{multi_listing_share * 100:5.1f}% listings from multi-listing hosts"
        )

    pd.DataFrame(summaries).sort_values("listing_count", ascending=False).to_csv(
        reports_directory / "model_feature_dataset_summary.csv", index=False
    )
    pd.DataFrame(availability_rows).to_csv(
        reports_directory / "model_feature_availability_by_city.csv", index=False
    )
    pd.DataFrame(amenity_rows).sort_values("listing_count", ascending=False).to_csv(
        reports_directory / "amenity_feature_summary_by_city.csv", index=False
    )
    write_feature_decisions(reports_directory / "feature_selection_decisions.txt")

    print("\nFeature preparation complete.")
    print(f"Model-ready datasets: {output_directory}")
    print(f"Reports: {reports_directory}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
