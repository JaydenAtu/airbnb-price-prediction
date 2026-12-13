"""Error analysis of the final models on the held-out test hosts.

Reads the test predictions written by script 12 (one file per city) and asks:
  * Where does each city's model do well or badly?  (by price decile, by room type,
    and for listings with and without review scores)
  * Is the error systematic?  The median predicted/actual ratio per price decile shows
    whether cheap listings are over-predicted and expensive ones under-predicted.
  * Why do RMSE and R-squared look so poor?  How much of the squared error comes from
    the few most expensive listings?
  * Which individual listings have the largest errors?  (exported for inspection
    without host identifiers)

Cities use different currencies, so cross-city comparisons use scale-free measures
only: MdAPE (median absolute percentage error), MAE as a % of the city's median price,
the share of listings predicted within +/-20% and +/-50%, and the improvement over the
median baseline. MAE and RMSE themselves are only compared within a city.

Run from the Project_1 folder, after script 12:
    python src/13_error_analysis.py
"""
from __future__ import annotations
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from common import CITIES, FIGURE_DIR, REPORT_DIR, city_slug

FINAL_DIR = REPORT_DIR / "final_models"

def load_predictions() -> pd.DataFrame:
    parts = []
    for city in CITIES:
        path = FINAL_DIR / f"{city_slug(city)}_test_predictions.csv"
        if path.exists():
            part = pd.read_csv(path, low_memory=False)
            part.insert(0, "city", city)
            parts.append(part)
    if not parts:
        raise FileNotFoundError(f"No test predictions in {FINAL_DIR}. Run script 12 first.")
    data = pd.concat(parts, ignore_index=True)
    data["abs_error"] = (data["predicted_price"] - data["actual_price"]).abs()
    data["ape_pct"] = 100 * data["abs_error"] / data["actual_price"]
    data["pred_to_actual"] = data["predicted_price"] / data["actual_price"]
    data["baseline_abs_error"] = (data["pred_median_baseline"] - data["actual_price"]).abs()
    return data


def describe(group: pd.DataFrame) -> pd.Series:
    """Scale-free summary of one group of test listings."""
    squared = (group["predicted_price"] - group["actual_price"]) ** 2
    top_share = squared.nlargest(max(1, int(np.ceil(0.01 * len(group))))).sum() / squared.sum()
    return pd.Series({
        "test_listings": len(group),
        "median_actual_price": group["actual_price"].median(),
        "mae": group["abs_error"].mean(),
        "mae_pct_of_median_price": 100 * group["abs_error"].mean() / group["actual_price"].median(),
        "mdape_pct": group["ape_pct"].median(),
        "within_20pct": 100 * (group["ape_pct"] <= 20).mean(),
        "within_50pct": 100 * (group["ape_pct"] <= 50).mean(),
        "median_pred_to_actual": group["pred_to_actual"].median(),
        "mae_improvement_vs_baseline_pct":
            100 * (1 - group["abs_error"].mean() / group["baseline_abs_error"].mean()),
        "top1pct_errors_share_of_squared_error_pct": 100 * top_share,
        "extreme_share_of_squared_error_pct":
            100 * squared[group["price_band"] == "extreme"].sum() / squared.sum(),
    })


def by_price_decile(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for city, part in data.groupby("city", sort=False):
        deciles = pd.qcut(part["actual_price"].rank(method="first"), 10, labels=range(1, 11))
        for decile, group in part.groupby(deciles, observed=True):
            rows.append({"city": city, "price_decile": int(decile),
                         "min_actual_price": group["actual_price"].min(),
                         "max_actual_price": group["actual_price"].max(),
                         **describe(group)[["test_listings", "mae", "mdape_pct",
                                            "median_pred_to_actual"]].to_dict()})
    return pd.DataFrame(rows)


def by_segment(data: pd.DataFrame, column: str, min_listings: int = 30) -> pd.DataFrame:
    rows = []
    for (city, value), group in data.groupby(["city", column], sort=False):
        if len(group) >= min_listings:
            summary = describe(group)
            rows.append({"city": city, column: value,
                         **summary[["test_listings", "median_actual_price", "mae", "mdape_pct",
                                    "within_20pct", "median_pred_to_actual"]].to_dict()})
    return pd.DataFrame(rows)


def largest_errors(data: pd.DataFrame, per_city: int = 10) -> pd.DataFrame:
    keep = ["city", "listing_id", "actual_price", "predicted_price", "pred_to_actual",
            "abs_error", "price_band", "room_type", "property_type", "neighbourhood",
            "accommodates", "bedrooms", "has_review_scores", "selected_model"]
    return (data.sort_values("abs_error", ascending=False).groupby("city", sort=False)
            .head(per_city)[keep].reset_index(drop=True))


def make_figures(data: pd.DataFrame, comparison: pd.DataFrame, deciles: pd.DataFrame) -> None:
    cities = [c for c in CITIES if c in set(data["city"])]

    # 1. Actual vs predicted, one panel per city (log scales: prices span 3-4 orders).
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), squeeze=False)
    for ax, city in zip(axes.ravel(), cities):
        part = data[data["city"] == city]
        currency = comparison.loc[city, "currency"]
        colours = np.where(part["price_band"] == "extreme", "#C44E52", "#4C72B0")
        ax.scatter(part["actual_price"], part["predicted_price"].clip(lower=1), s=4, alpha=0.25,
                   c=colours, linewidths=0)
        low, high = part["actual_price"].min(), part["actual_price"].max()
        ax.plot([low, high], [low, high], "k--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{city} ({currency})  MdAPE {comparison.loc[city, 'mdape_pct']:.0f}%")
        ax.grid(alpha=0.2, which="both")
    for ax in axes.ravel()[len(cities):]:
        ax.set_visible(False)
    fig.supxlabel("Actual advertised price (local currency, log scale)")
    fig.supylabel("Predicted price (log scale)")
    fig.suptitle("Test hosts: predicted vs actual (red = above the training P99; dashed = perfect)",
                 fontsize=13)
    fig.tight_layout(rect=(0.015, 0, 1, 1))         # leave room for the shared y label
    fig.savefig(FIGURE_DIR / "error_actual_vs_predicted.png", dpi=130)
    plt.close(fig)

    # 2. Systematic bias by price decile: the model pulls every price towards the middle.
    fig, ax = plt.subplots(figsize=(10, 6))
    for city in cities:
        part = deciles[deciles["city"] == city]
        ax.plot(part["price_decile"], part["median_pred_to_actual"], marker="o", ms=3, label=city)
    ax.axhline(1, color="black", lw=1)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())     # keep only the labelled ticks below
    ax.set_yticks([0.25, 0.5, 0.75, 1, 1.5, 2], ["0.25", "0.5", "0.75", "1 (exact)", "1.5", "2"])
    ax.set_ylim(0.2, 2.2)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Actual-price decile within the city (1 = cheapest 10%)")
    ax.set_ylabel("Median predicted / actual price")
    ax.set_title("Cheap listings are over-predicted, expensive ones under-predicted")
    ax.grid(alpha=0.25, which="both")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "error_bias_by_price_decile.png", dpi=150)
    plt.close(fig)

    # 3. Scale-free comparison across cities: model vs baseline MdAPE.
    ordered = comparison.loc[cities].sort_values("mdape_pct")
    baseline_mdape = data.assign(
        base_ape=100 * data["baseline_abs_error"] / data["actual_price"]
    ).groupby("city")["base_ape"].median()
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(ordered))
    ax.bar(x - 0.2, baseline_mdape.loc[ordered.index], width=0.4, color="#C9C9C9",
           label="median baseline")
    ax.bar(x + 0.2, ordered["mdape_pct"], width=0.4, color="#4C72B0", label="final model")
    ax.set_xticks(x, ordered.index, rotation=25)
    ax.set_ylabel("Median absolute % error (MdAPE)")
    ax.set_title("Typical percentage error on unseen hosts (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "error_mdape_by_city.png", dpi=150)
    plt.close(fig)


def main() -> None:
    data = load_predictions()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    currency = pd.read_csv(REPORT_DIR / "final_model_selection_by_city.csv").set_index("city")["currency"]
    comparison = pd.DataFrame({city: describe(group)
                               for city, group in data.groupby("city", sort=False)}).T
    comparison.insert(0, "currency", currency.reindex(comparison.index))
    comparison.insert(1, "selected_model", data.groupby("city", sort=False)["selected_model"].first())
    deciles = by_price_decile(data)
    room_types = by_segment(data, "room_type")
    reviewed = by_segment(data.assign(review_scores=np.where(
        data["has_review_scores"], "has review scores", "no review scores")), "review_scores")

    comparison.round(3).to_csv(REPORT_DIR / "error_analysis_city_comparison.csv")
    deciles.round(3).to_csv(REPORT_DIR / "error_analysis_by_price_decile.csv", index=False)
    room_types.round(3).to_csv(REPORT_DIR / "error_analysis_by_room_type.csv", index=False)
    reviewed.round(3).to_csv(REPORT_DIR / "error_analysis_by_review_availability.csv", index=False)
    largest_errors(data).round(3).to_csv(REPORT_DIR / "error_analysis_largest_errors.csv",
                                         index=False)
    make_figures(data, comparison, deciles)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("CROSS-CITY COMPARISON (scale-free measures, test hosts)")
        print(comparison.round(2).to_string())
        print("\nMEDIAN PREDICTED/ACTUAL BY PRICE DECILE (1 = cheapest)")
        print(deciles.pivot(index="city", columns="price_decile",
                            values="median_pred_to_actual").round(2).to_string())
        print("\nMdAPE BY ROOM TYPE (%)")
        print(room_types.pivot(index="city", columns="room_type",
                               values="mdape_pct").round(1).to_string())
        print("\nMdAPE WITH AND WITHOUT REVIEW SCORES (%)")
        print(reviewed.pivot(index="city", columns="review_scores",
                             values="mdape_pct").round(1).to_string())
    print(f"\nReports: {REPORT_DIR}\nFigures: {FIGURE_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
