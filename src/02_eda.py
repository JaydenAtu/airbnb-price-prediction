"""Exploratory data analysis for the Airbnb listing-price project."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
listings_path = root / "data" / "raw" / "Listings.csv"
report_directory = root / "outputs" / "reports"
figures_directory = root / "outputs" / "figures"

report_directory.mkdir(parents=True, exist_ok=True)
figures_directory.mkdir(parents=True, exist_ok=True)

# These numeric fields are useful to explore against listing price.
numeric_features = [
    "accommodates",
    "bedrooms",
    "host_total_listings_count",
    "minimum_nights",
    "maximum_nights",
    "latitude",
    "longitude",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
]

def load_listings(path: Path) -> pd.DataFrame:
    try:
        data = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        # latin1 can decode every byte. Some source text may still display
        # imperfectly, but this does not affect the numeric analysis.
        data = pd.read_csv(path, encoding="latin1", low_memory=False)

    return data

def save_table(data: pd.DataFrame, filename: str) -> None:
    data.to_csv(report_directory / filename, index=False)
    print(f"Saved report: {report_directory / filename}")

def plot_city_listing_counts(data: pd.DataFrame) -> None:
    counts = data["city"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    counts.plot(kind="barh", ax=ax)
    ax.set_title("Number of Airbnb Listings by City")
    ax.set_xlabel("Number of listings")
    ax.set_ylabel("City")
    fig.tight_layout()
    fig.savefig(figures_directory / "01_listing_counts_by_city.png", dpi=180)
    plt.close(fig)

def plot_missing_values(missing: pd.DataFrame) -> None:
    top = missing.loc[missing["missing_count"] > 0].head(15).sort_values(
        "missing_percent", ascending=True
    )
    if top.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["column"], top["missing_percent"])
    ax.set_title("Top 15 Columns by Missing-Value Percentage")
    ax.set_xlabel("Missing values (%)")
    ax.set_ylabel("Column")
    fig.tight_layout()
    fig.savefig(figures_directory / "02_missing_values_top15.png", dpi=180)
    plt.close(fig)

def plot_price_distributions_by_city(data: pd.DataFrame) -> None:
    valid = data.loc[data["price_eda"].notna() & (data["price_eda"] > 0)].copy()
    cities = sorted(valid["city"].dropna().unique())
    ncols = 2
    nrows = math.ceil(len(cities) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, city in zip(axes, cities):
        city_prices = valid.loc[valid["city"] == city, "price_eda"]
        # Limit the display to the city's 99th percentile so extreme values
        # do not hide the main distribution. No records are deleted.
        upper = city_prices.quantile(0.99)
        displayed = city_prices.loc[city_prices <= upper]
        ax.hist(displayed, bins=40)
        ax.set_title(f"{city} (displayed through 99th percentile)")
        ax.set_xlabel("Price in local currency")
        ax.set_ylabel("Number of listings")

    for ax in axes[len(cities):]:
        ax.set_visible(False)

    fig.suptitle("Listing Price Distributions Within Each City", y=1.01, fontsize=15)
    fig.tight_layout()
    fig.savefig(figures_directory / "03_price_distributions_by_city.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)


def plot_price_by_room_type(data: pd.DataFrame) -> None:
    valid = data.loc[
        data["price_eda"].notna()
        & (data["price_eda"] > 0)
        & data["room_type"].notna()
    ].copy()
    cities = sorted(valid["city"].dropna().unique())
    room_types = sorted(valid["room_type"].dropna().unique())

    ncols = 2
    nrows = math.ceil(len(cities) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.5 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, city in zip(axes, cities):
        city_data = valid.loc[valid["city"] == city]
        box_data = []
        labels = []

        for room_type in room_types:
            values = city_data.loc[
                city_data["room_type"] == room_type, "price_eda"
            ]
            if len(values) >= 10:
                # Visual-only cap at the city's 99th percentile.
                upper = city_data["price_eda"].quantile(0.99)
                values = values.loc[values <= upper]
                box_data.append(values.to_numpy())
                labels.append(room_type)

        if box_data:
            ax.boxplot(box_data, showfliers=False)
            ax.set_xticks(range(1, len(labels) + 1), labels=labels, rotation=25,
                          ha="right")
            ax.set_yscale("log")
        ax.set_title(city)
        ax.set_ylabel("Price in local currency (log scale)")

    for ax in axes[len(cities):]:
        ax.set_visible(False)

    fig.suptitle("Listing Prices by Room Type Within Each City", y=1.01, fontsize=15)
    fig.tight_layout()
    fig.savefig(figures_directory / "04_price_by_room_type_and_city.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    df = load_listings(listings_path)
    df["price_eda"] = pd.to_numeric(df["price"], errors="coerce")
    total_rows = len(df)
    missing_or_unparseable_prices = int(df["price_eda"].isna().sum())
    non_positive_prices = int((df["price_eda"] <= 0).sum())
    valid_prices = df.loc[df["price_eda"] > 0].copy()

    print("\nEXPLORATORY DATA ANALYSIS")
    print(f"Listings rows: {total_rows:,}")
    print(f"Listings columns: {len(df.columns) - 1:,}")
    print(f"Unique cities: {df['city'].nunique(dropna=True):,}")
    print(f"Missing/unparseable prices: {missing_or_unparseable_prices:,}")
    print(f"Non-positive prices: {non_positive_prices:,}")
    print(f"Listings with positive prices: {len(valid_prices):,}")

    # Missing values across the original columns
    missing = pd.DataFrame({
        "column": df.drop(columns="price_eda").columns,
        "missing_count": df.drop(columns="price_eda").isna().sum().values,
    })
    missing["missing_percent"] = (
        missing["missing_count"] / total_rows * 100
    ).round(2)
    missing = missing.sort_values("missing_percent", ascending=False)
    save_table(missing, "eda_missing_values.csv")

    # Listing counts by city
    city_counts = (
        df.groupby("city", dropna=False)
        .size()
        .reset_index(name="listing_count")
        .sort_values("listing_count", ascending=False)
    )
    save_table(city_counts, "eda_listing_counts_by_city.csv")

    # Price distribution summaries within each city since prices are in different local currencies
    price_summary = (
        valid_prices.groupby("city")["price_eda"]
        .agg(
            listing_count="count",
            minimum="min",
            q25=lambda x: x.quantile(0.25),
            median="median",
            mean="mean",
            q75=lambda x: x.quantile(0.75),
            p90=lambda x: x.quantile(0.90),
            p95=lambda x: x.quantile(0.95),
            p99=lambda x: x.quantile(0.99),
            maximum="max",
        )
        .reset_index()
    )
    save_table(price_summary, "eda_price_summary_by_city_local_currency.csv")

    # 4. Price distribution by room type within each city.
    room_summary = (
        valid_prices.dropna(subset=["room_type"])
        .groupby(["city", "room_type"])["price_eda"]
        .agg(
            listing_count="count",
            median_price="median",
            mean_price="mean",
            p25=lambda x: x.quantile(0.25),
            p75=lambda x: x.quantile(0.75),
        )
        .reset_index()
        .sort_values(["city", "median_price"], ascending=[True, False])
    )
    save_table(room_summary, "eda_price_by_room_type_and_city.csv")

    # 5. Outlier inspection diagnostics.
    outlier_rows = []
    for city, group in valid_prices.groupby("city"):
        threshold = group["price_eda"].quantile(0.99)
        count_above = int((group["price_eda"] > threshold).sum())
        outlier_rows.append({
            "city": city,
            "p99_price_threshold_local_currency": threshold,
            "count_above_p99": count_above,
            "percent_above_p99": round(count_above / len(group) * 100, 3),
            "interpretation": "Review these observations; do not delete automatically.",
        })
    outlier_diagnostics = pd.DataFrame(outlier_rows)
    save_table(outlier_diagnostics, "eda_price_outlier_diagnostics_by_city.csv")

    # 6. Spearman correlations calculated separately within each city.
    correlation_rows = []
    features_present = [col for col in numeric_features if col in df.columns]
    for city, group in valid_prices.groupby("city"):
        for feature in features_present:
            pairs = group[["price_eda", feature]].copy()
            pairs[feature] = pd.to_numeric(pairs[feature], errors="coerce")
            pairs = pairs.dropna()
            corr = pairs["price_eda"].corr(pairs[feature], method="spearman")
            correlation_rows.append({
                "city": city,
                "feature": feature,
                "spearman_correlation_with_price": corr,
                "observations": len(pairs),
            })
    correlations = pd.DataFrame(correlation_rows)
    save_table(correlations, "eda_numeric_price_correlations_by_city.csv")

    summary_path = report_directory / "eda_overview.txt"
    with summary_path.open("w", encoding="utf-8") as file:
        file.write("AIRBNB LISTINGS EXPLORATORY DATA ANALYSIS\n")
        file.write(f"Listings rows: {total_rows:,}\n")
        file.write(f"Listings columns: {len(df.columns) - 1:,}\n")
        file.write(f"Unique cities: {df['city'].nunique(dropna=True):,}\n")
        file.write(f"Missing/unparseable prices: {missing_or_unparseable_prices:,}\n")
        file.write(f"Non-positive prices: {non_positive_prices:,}\n")
        file.write(f"Positive-price listings: {len(valid_prices):,}\n\n")
        file.write("IMPORTANT NOTES\n")
        file.write("- Prices are still in each city's local currency at this stage.\n")
        file.write("- Price summaries and price relationships are calculated within city.\n")
        file.write("- Price values above the 99th percentile are not deleted.\n")
        file.write("- The raw Listings.csv file is not modified.\n")
    print(f"Saved report: {summary_path}")

    # Figures
    plot_city_listing_counts(df)
    plot_missing_values(missing)
    plot_price_distributions_by_city(df)
    plot_price_by_room_type(df)

    print("\nEDA completed successfully.")
    print(f"Reports saved in: {report_directory}")
    print(f"Figures saved in: {figures_directory}")


if __name__ == "__main__":
    main()
