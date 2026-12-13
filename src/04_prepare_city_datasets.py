"""Prepare separate city-specific datasets for Airbnb listing-price modelling.
- Keep the original advertised price in each city's local currency.
- Do not convert prices to USD because the supplied Listings.csv does not
  identify the date on which each listing price was captured.
- Create one modelling dataset per city, as expressly permitted by the brief.
"""

from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

# One shared city -> currency table and file-name helper (common.py).
from common import CITY_CURRENCY as city_currency, city_slug as slugify

root = Path(__file__).resolve().parents[1]
input_path = root / "data" / "processed" / "listings_valid_price.csv"
city_output_dir = root / "data" / "processed" / "by_city"
reports_directory = root / "outputs" / "reports"


def main() -> None:
    data = pd.read_csv(input_path, low_memory=False)

    required = {"listing_id", "city", "price"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            "Cleaned Listings dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )

    data["price"] = pd.to_numeric(data["price"], errors="coerce")
    invalid_price_count = int(
        data["price"].isna().sum() + (data["price"].le(0) & data["price"].notna()).sum()
    )
    if invalid_price_count:
        raise ValueError(
            f"The cleaned dataset still contains {invalid_price_count:,} invalid prices. "
            "Re-run the cleaning script and inspect its exclusions report."
        )

    if data["listing_id"].isna().any():
        raise ValueError("The cleaned dataset contains missing listing_id values.")
    duplicate_ids = int(data["listing_id"].duplicated().sum())
    if duplicate_ids:
        raise ValueError(
            f"The cleaned dataset contains {duplicate_ids:,} duplicate listing_id rows. "
            "Investigate them before modelling."
        )

    observed_cities = set(data["city"].dropna().unique())
    unmapped_cities = sorted(observed_cities.difference(city_currency))
    if unmapped_cities:
        raise ValueError(
            "No currency mapping is defined for: " + ", ".join(unmapped_cities)
        )

    expected_currency = data["city"].map(city_currency)
    if "currency" in data.columns:
        mismatched = data["currency"].notna() & data["currency"].ne(expected_currency)
        if mismatched.any():
            examples = data.loc[mismatched, ["city", "currency"]].drop_duplicates()
            raise ValueError(
                "Existing currency values conflict with the city mapping:\n"
                + examples.to_string(index=False)
            )
    data["currency"] = expected_currency

    city_output_dir.mkdir(parents=True, exist_ok=True)
    reports_directory.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []

    for city in sorted(observed_cities):
        city_data = data.loc[data["city"].eq(city)].copy()
        currency = city_currency[city]
        output_path = city_output_dir / f"{slugify(city)}_listings.csv"
        city_data.to_csv(output_path, index=False)

        summaries.append(
            {
                "city": city,
                "currency": currency,
                "listing_count": int(len(city_data)),
                "unique_listing_ids": int(city_data["listing_id"].nunique()),
                "minimum_price_local": float(city_data["price"].min()),
                "median_price_local": float(city_data["price"].median()),
                "mean_price_local": float(city_data["price"].mean()),
                "95th_percentile_price_local": float(city_data["price"].quantile(0.95)),
                "maximum_price_local": float(city_data["price"].max()),
                "output_file": str(output_path.relative_to(root)),
            }
        )
        print(f"  {city:16s} {len(city_data):>8,} listings | {currency} | {output_path.name}")

    summary_df = pd.DataFrame(summaries).sort_values("listing_count", ascending=False)
    summary_path = reports_directory / "city_model_dataset_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    decision_path = reports_directory / "currency_modelling_decision.txt"
    decision_text = [
        "CURRENCY AND MODELLING APPROACH",
        "Selected approach: separate city-specific price models.",
        "",
        "The advertised price remains in the local currency supplied for that city.",
        "No foreign-exchange conversion has been applied.",
        "",
        "Reason:",
        "Listings.csv does not contain a listing-price observation or scrape date.",
        "The host_since field records when a host joined Airbnb and therefore is not the price observation date.",
        "The Reviews.date field records when a review was posted not the price observation date.",
        "Without an appropriately dated observation point, a historically aligned FX rate cannot be selected confidently.",
        "",
        "Each city's model will predict prices in that city's local currency.",
        "MAE and RMSE will be compared between algorithms within the same city only.",
        "Absolute MAE/RMSE values will not be ranked across cities with different currencies.",
        "R-squared will be reported per city and interpreted in the context of each city's data.",
        "",
        "The currency column is retained as metadata and will not be used as a model feature "
        "inside a city-specific model because it is constant within each city's dataset.",
    ]
    decision_path.write_text("\n".join(decision_text) + "\n", encoding="utf-8")

    print("\nCITY DATASET SUMMARY")
    print(summary_df[["city", "currency", "listing_count", "median_price_local"]].to_string(index=False))
    print(f"\nPrepared {len(summaries)} city-specific datasets.")
    print(f"Summary saved to: {summary_path}")
    print(f"Decision note saved to: {decision_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
