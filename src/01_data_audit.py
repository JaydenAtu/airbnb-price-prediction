from __future__ import annotations
from pathlib import Path
import sys
import pandas as pd
from common import CITY_CURRENCY as city_currency  # one shared city -> currency table

root = Path(__file__).resolve().parents[1]
raw_directory = root / "data" / "raw"
report_directory = root / "outputs" / "reports"
chunk_size = 300_000

def require_file(filename: str) -> Path:
    path = raw_directory / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {filename}. Copy it into this folder: {raw_directory}"
        )
    return path

def write_csv(data: pd.DataFrame, filename: str) -> None:
    report_directory.mkdir(parents=True, exist_ok=True)
    data.to_csv(report_directory / filename, index=False)

def audit_reviews(reviews_path: Path, listing_ids: set[str]) -> dict[str, object]:
    required_columns = {"listing_id", "review_id", "date", "reviewer_id"}
    total_rows = 0
    null_review_ids = 0
    null_listing_ids = 0
    unmatched_listing_ids = 0
    invalid_review_dates = 0
    min_review_date = None
    max_review_date = None

    # Keep IDs only, not the entire 5.3-million-row DataFrame.
    seen_review_ids: set[str] = set()
    duplicated_review_ids: set[str] = set()

    reader = pd.read_csv(
        reviews_path,
        usecols=lambda column: column in required_columns,
        dtype={"listing_id": "string", "review_id": "string", "reviewer_id": "string"},
        chunksize=chunk_size,
        encoding="utf-8-sig",
    )

    for chunk in reader:
        missing_columns = required_columns.difference(chunk.columns)
        if missing_columns:
            raise ValueError(
                f"Reviews.csv is missing expected columns: {sorted(missing_columns)}"
            )

        total_rows += len(chunk)
        null_review_ids += int(chunk["review_id"].isna().sum())
        null_listing_ids += int(chunk["listing_id"].isna().sum())

        review_id_counts = chunk["review_id"].value_counts(dropna=True)
        current_ids = set(review_id_counts.index)

        # IDs repeated within this chunk or already seen in an earlier chunk.
        duplicated_review_ids.update(
            review_id_counts[review_id_counts > 1].index.astype(str)
        )
        duplicated_review_ids.update(current_ids.intersection(seen_review_ids))
        seen_review_ids.update(current_ids)

        unmatched_listing_ids += int(
            (~chunk["listing_id"].isin(listing_ids)).sum()
        )

        review_dates = pd.to_datetime(chunk["date"], errors="coerce")
        invalid_review_dates += int(review_dates.isna().sum())
        chunk_min = review_dates.min()
        chunk_max = review_dates.max()

        if pd.notna(chunk_min) and (min_review_date is None or chunk_min < min_review_date):
            min_review_date = chunk_min
        if pd.notna(chunk_max) and (max_review_date is None or chunk_max > max_review_date):
            max_review_date = chunk_max

    non_null_review_ids = total_rows - null_review_ids
    duplicate_review_id_rows = non_null_review_ids - len(seen_review_ids)

    return {
        "rows": total_rows,
        "columns": 4,
        "unique_review_ids": len(seen_review_ids),
        "null_review_ids": null_review_ids,
        "duplicate_review_id_rows": duplicate_review_id_rows,
        "distinct_duplicated_review_ids": len(duplicated_review_ids),
        "null_listing_ids": null_listing_ids,
        "unmatched_listing_ids": unmatched_listing_ids,
        "invalid_review_dates": invalid_review_dates,
        "min_review_date": min_review_date,
        "max_review_date": max_review_date,
    }

def main() -> None:
    report_directory.mkdir(parents=True, exist_ok=True)
    listings_path = require_file("Listings.csv")
    reviews_path = require_file("Reviews.csv")
    listings_dict_path = require_file("Listings_data_dictionary.csv")
    reviews_dict_path = require_file("Reviews_data_dictionary.csv")
    # The updated file contains a small number of invalid UTF-8 bytes.
    # Replacing only undecodable bytes preserves the valid UTF-8 text.
    listings = pd.read_csv(
        listings_path,
        low_memory=False,
        encoding="utf-8",
        encoding_errors="replace",
    )

    required_listing_columns = {"listing_id", "host_id", "city", "price", "host_since"}
    missing_columns = required_listing_columns.difference(listings.columns)
    if missing_columns:
        raise ValueError(
            f"Listings.csv is missing expected columns: {sorted(missing_columns)}"
        )

    listing_id_nulls = int(listings["listing_id"].isna().sum())
    listing_id_duplicate_rows = int(listings["listing_id"].duplicated().sum())

    city_counts = (
        listings["city"].value_counts(dropna=False)
        .rename_axis("city")
        .reset_index(name="listing_count")
    )
    city_counts["currency"] = city_counts["city"].map(city_currency)
    write_csv(city_counts, "listing_counts_by_city.csv")

    unknown_cities = sorted(
        str(city)
        for city in listings["city"].dropna().unique()
        if city not in city_currency
    )
    currency_map = pd.DataFrame(
        [{"city": city, "currency": currency} for city, currency in city_currency.items()]
    )
    write_csv(currency_map, "city_currency_mapping.csv")

    missing_summary = pd.DataFrame(
        {
            "column": listings.columns,
            "missing_count": listings.isna().sum().values,
            "missing_percent": (listings.isna().mean().values * 100).round(2),
        }
    ).sort_values("missing_count", ascending=False)
    write_csv(missing_summary, "listing_missing_values.csv")

    price = pd.to_numeric(listings["price"], errors="coerce")
    price_frame = listings[["city"]].copy()
    price_frame["price_local"] = price
    price_summary = (
        price_frame.groupby("city", dropna=False)["price_local"]
        .agg(
            records="count",
            min_price="min",
            median_price="median",
            mean_price="mean",
            p90_price=lambda values: values.quantile(0.90),
            p99_price=lambda values: values.quantile(0.99),
            max_price="max",
        )
        .reset_index()
    )
    price_summary["currency"] = price_summary["city"].map(city_currency)
    write_csv(price_summary, "price_summary_by_city_local_currency.csv")

    host_since = pd.to_datetime(listings["host_since"], errors="coerce")
    listing_ids = set(listings["listing_id"].dropna().astype("string"))

    print("Auditing Reviews.csv in chunks ...")
    reviews = audit_reviews(reviews_path, listing_ids)

    listings_dictionary = pd.read_csv(listings_dict_path, encoding="utf-8-sig")
    reviews_dictionary = pd.read_csv(reviews_dict_path, encoding="utf-8-sig")

    summary_lines = [
        "AIRBNB SOURCE DATA AUDIT",
        f"Listings rows: {len(listings):,}",
        f"Listings columns: {len(listings.columns):,}",
        f"Unique cities: {listings['city'].nunique(dropna=True):,}",
        f"Unique hosts: {listings['host_id'].nunique(dropna=True):,}",
        f"Null listing_id values: {listing_id_nulls:,}",
        f"Duplicate listing_id rows: {listing_id_duplicate_rows:,}",
        f"Non-positive prices: {(price <= 0).sum():,}",
        f"Unparseable prices: {price.isna().sum():,}",
        f"host_since minimum: {host_since.min()}",
        f"host_since maximum: {host_since.max()}",
        f"Missing/unparseable host_since values: {host_since.isna().sum():,}",
        "",
        f"Reviews rows: {reviews['rows']:,}",
        f"Reviews columns: {reviews['columns']:,}",
        f"Unique review_id values: {reviews['unique_review_ids']:,}",
        f"Null review_id values: {reviews['null_review_ids']:,}",
        f"Duplicate review_id rows (repeat occurrences): {reviews['duplicate_review_id_rows']:,}",
        f"Distinct review_id values involved in duplicates: {reviews['distinct_duplicated_review_ids']:,}",
        f"Null review listing_id values: {reviews['null_listing_ids']:,}",
        f"Review rows with unmatched listing_id: {reviews['unmatched_listing_ids']:,}",
        f"Invalid/missing review dates: {reviews['invalid_review_dates']:,}",
        f"Review date minimum: {reviews['min_review_date']}",
        f"Review date maximum: {reviews['max_review_date']}",
        "",
        f"Listings data-dictionary fields: {len(listings_dictionary):,}",
        f"Reviews data-dictionary fields: {len(reviews_dictionary):,}",
        f"Listings CSV fields: {len(listings.columns):,}",
        "Reviews CSV fields: 4",
        "",
        f"Cities without a currency mapping: {unknown_cities if unknown_cities else 'None'}",
        "",
        "The Reviews.csv file is audited separately and is not automatically used as a model feature table.",
    ]

    summary_path = report_directory / "data_audit_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n".join(summary_lines))
    print(f"\nAudit files saved to: {report_directory}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"AUDIT FAILED: {exc}", file=sys.stderr)
        raise
