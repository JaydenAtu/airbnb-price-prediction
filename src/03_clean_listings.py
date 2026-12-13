"""Creating a cleaned Listings dataset for the Airbnb price project.

This script deliberately makes only a small number of irreversible decisions:
1. Parse the listing price into a numeric value.
2. Exclude rows whose target price is missing, unparseable, zero, or negative.
3. Attach the city's local currency code for later currency standardisation.

It does NOT remove high-price outliers, impute missing predictor values, or drop
predictor columns. Those decisions will be made after further EDA and inside the
model preprocessing pipeline where appropriate.
"""

from __future__ import annotations
from pathlib import Path
import sys
import pandas as pd
from common import CITY_CURRENCY  # one shared city -> currency table

root = Path(__file__).resolve().parents[1]
raw_listings_path = root / "data" / "raw" / "Listings.csv"
processed_directory = root / "data" / "processed"
reports_directory = root / "outputs" / "reports"

def read_listings(path: Path) -> pd.DataFrame:
    """Read the CSV while tolerating unusual byte sequences in text fields."""
    try:
        return pd.read_csv(
            path,
            encoding="utf-8",
            encoding_errors="replace",
            low_memory=False,
        )
    except UnicodeDecodeError:
        # Fallback for files exported using a Windows Western encoding.
        return pd.read_csv(path, encoding="cp1252", low_memory=False)


def parse_price(series: pd.Series) -> pd.Series:
    """Convert price values to numbers without changing the original CSV."""
    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def main() -> None:
    listings = read_listings(raw_listings_path)

    required_columns = {"listing_id", "city", "price"}
    missing_columns = required_columns.difference(listings.columns)
    if missing_columns:
        raise ValueError(
            "Listings.csv is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    original_rows = len(listings)
    listings["price"] = parse_price(listings["price"])

    # Record why a row is excluded so the cleaning decision remains auditable.
    invalid_price_mask = listings["price"].isna() | (listings["price"] <= 0)
    # Only non-identifying columns are exported: the brief asks us not to expose host
    # information unnecessarily, and listing_id is enough to trace each excluded row.
    audit_columns = ["listing_id", "city", "neighbourhood", "property_type", "room_type",
                     "accommodates", "price"]
    invalid_rows = listings.loc[invalid_price_mask, audit_columns].copy()
    invalid_rows["exclusion_reason"] = "Price is missing, unparseable, zero, or negative"

    cleaned = listings.loc[~invalid_price_mask].copy()

    cleaned["currency"] = cleaned["city"].map(CITY_CURRENCY)
    unmapped_cities = sorted(cleaned.loc[cleaned["currency"].isna(), "city"].dropna().unique())
    if unmapped_cities:
        raise ValueError(
            "No currency mapping exists for these cities: " + ", ".join(unmapped_cities)
        )

    processed_directory.mkdir(parents=True, exist_ok=True)
    reports_directory.mkdir(parents=True, exist_ok=True)

    processed_path = processed_directory / "listings_valid_price.csv"
    excluded_path = reports_directory / "invalid_price_listings.csv"
    summary_path = reports_directory / "cleaning_stage1_summary.txt"
    city_counts_path = reports_directory / "cleaned_listing_counts_by_city.csv"

    cleaned.to_csv(processed_path, index=False)
    invalid_rows.to_csv(excluded_path, index=False)

    city_counts = (
        cleaned.groupby(["city", "currency"], dropna=False)
        .size()
        .reset_index(name="valid_price_listing_count")
        .sort_values("valid_price_listing_count", ascending=False)
    )
    city_counts.to_csv(city_counts_path, index=False)

    duplicate_listing_ids = int(cleaned["listing_id"].duplicated().sum())
    summary = [
        "AIRBNB LISTINGS CLEANING - STAGE 1",
        f"Original listing rows: {original_rows:,}",
        f"Rows excluded for invalid/non-positive price: {len(invalid_rows):,}",
        f"Rows retained: {len(cleaned):,}",
        f"Duplicate listing_id values among retained rows: {duplicate_listing_ids:,}",
        f"Unique cities retained: {cleaned['city'].nunique():,}",
        f"Unmapped cities: {len(unmapped_cities):,}",
        "",
        "DECISIONS",
        "- Invalid or non-positive target prices were excluded.",
        "- High-price observations were retained for further investigation.",
        "- Predictor columns were not dropped based on missingness alone.",
        "- Predictor missing values were not imputed at this stage.",
        "- Local prices were not converted to USD in this script.",
        "- The raw Listings.csv file was not modified.",
        "",
        "OUTPUT FILES",
        f"- {processed_path.relative_to(root)}",
        f"- {excluded_path.relative_to(root)}",
        f"- {city_counts_path.relative_to(root)}",
    ]
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")

    print("\nCLEANING SUMMARY")
    print(f"Original rows: {original_rows:,}")
    print(f"Excluded invalid/non-positive prices: {len(invalid_rows):,}")
    print(f"Retained rows: {len(cleaned):,}")
    print(f"Duplicate listing_id values retained: {duplicate_listing_ids:,}")
    print(f"Cities retained: {cleaned['city'].nunique()}")
    print("\nSaved:")
    print(f"- {processed_path}")
    print(f"- {excluded_path}")
    print(f"- {city_counts_path}")
    print(f"- {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
