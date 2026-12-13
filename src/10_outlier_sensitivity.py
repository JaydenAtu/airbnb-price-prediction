"""Outlier sensitivity experiment: should extreme prices be kept in TRAINING?

THE QUESTION
    A few listings have enormous prices (e.g. THB 300,000). They dominate RMSE and
    R-squared. Should the model be trained without them?

THE FAIR TEST
    Three training policies are compared. Everything else is held identical:
    same host-grouped splits, same model settings, same features, same test listings.

        full       - train on every valid positive-price listing
        trim_p99   - drop training listings priced above the TRAINING-set 99th percentile
        trim_p995  - drop training listings priced above the TRAINING-set 99.5th percentile

    Thresholds come from the training partition only, so no test information leaks in.

    Every policy is then scored on the SAME test listings, split into three populations:

        overall  - all test listings
        ordinary - test listings priced at or below the training P99 (the "normal" market)
        extreme  - test listings priced above the training P99 (the upper tail)

    Comparing policies only on the ordinary population answers "does trimming help
    normal listings?". Scoring on the extreme population answers "what does trimming
    cost us on the listings we removed?". Neither answer alone is enough.

NOTHING IS DELETED FROM THE DATA FILES. Trimming happens in memory, in training only.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Feature lists, loading, the split, the model and the metrics are shared with
# scripts 09, 11 and 12 (see common.py), so every experiment uses identical definitions.
from common import (CORE_GROUPS, ENHANCED_GROUPS, FIGURE_DIR, POPULATIONS, REPORT_DIR,
                    build_model, city_slug, host_grouped_split, load_city_features,
                    predict_price, resolve_cities, score_populations, split_columns)

report_directory = REPORT_DIR
figure_directory = FIGURE_DIR

# policy name -> training-price quantile used as the cut-off (None = keep everything)
policies = {"full": None, "trim_p99": 0.99, "trim_p995": 0.995}
populations = POPULATIONS
policy_order = ["median_baseline", "full", "trim_p99", "trim_p995"]

# What do the extreme listings actually look like?  (descriptive only)
def profile_price_tiers(data: pd.DataFrame, city: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe listings above the city's P99 / P99.5. This is an inspection of the
    records, not model fitting, so using the whole city's percentiles is fine here."""
    p99, p995 = data["price"].quantile([0.99, 0.995])
    median_price = data["price"].median()
    round_unit = 1000 if median_price >= 200 else 100

    d = data.copy()
    d["tier"] = np.where(d["price"] > p995, "above_p99.5",
                         np.where(d["price"] > p99, "p99_to_p99.5", "ordinary_le_p99"))
    d["is_round_price"] = (d["price"] % round_unit == 0)
    d["price_per_guest"] = d["price"] / d["accommodates"].clip(lower=1)
    d["is_private_or_shared"] = d["room_type"].isin(["Private room", "Shared room"])
    d["has_no_rating"] = d["review_scores_rating"].isna()

    profile = d.groupby("tier").agg(
        listings=("price", "size"),
        distinct_hosts=("host_id", "nunique"),
        min_price=("price", "min"),
        median_price=("price", "median"),
        pct_round_price=("is_round_price", lambda s: 100 * s.mean()),
        pct_private_or_shared_room=("is_private_or_shared", lambda s: 100 * s.mean()),
        pct_no_rating=("has_no_rating", lambda s: 100 * s.mean()),
        median_price_per_guest=("price_per_guest", "median"),
    ).round(1).reset_index()
    profile.insert(0, "city", city)
    profile["round_price_unit"] = round_unit

    # Record-level view of the upper tail. host_id is deliberately NOT exported (privacy);
    # instead we count how many tail listings share the same host and the same price.
    tail = d[d["price"] > p99].copy()
    segment_median = d.groupby("room_type")["price"].transform("median")
    tail["price_to_room_type_median"] = (tail["price"] / segment_median.loc[tail.index]).round(1)
    tail["same_host_same_price_n"] = tail.groupby(["host_id", "price"])["listing_id"].transform("size")
    tail["tail_listings_same_host"] = tail.groupby("host_id")["listing_id"].transform("size")
    keep = [
        "city", "listing_id", "price", "tier", "room_type", "property_type", "accommodates",
        "bedrooms", "neighbourhood", "minimum_nights", "review_scores_rating",
        "price_per_guest", "price_to_room_type_median", "is_round_price",
        "same_host_same_price_n", "tail_listings_same_host",
    ]
    records = tail[keep].sort_values("price", ascending=False)
    return profile, records

# The experiment
def run_experiment(data: pd.DataFrame, city: str, args: argparse.Namespace):
    numeric, categorical = split_columns(
        ENHANCED_GROUPS if args.feature_set == "enhanced" else CORE_GROUPS)
    columns = numeric + categorical

    y = data["price"].to_numpy(dtype=float)
    rows: list[dict] = []
    example_predictions: dict[str, tuple] = {}

    for repeat in range(args.repeats):
        seed = 100 + repeat  # same seeds as script 09, so these splits match earlier results
        train_idx, test_idx = host_grouped_split(data, args.test_size, seed)  # checks for host leakage

        X_train, X_test = data.iloc[train_idx][columns], data.iloc[test_idx][columns]
        y_train, y_test = y[train_idx], y[test_idx]
        p99 = float(np.quantile(y_train, 0.99))  # ONE evaluation cut-off shared by all policies

        # Reference point: always predict the training median.
        baseline = np.full(len(y_test), float(np.median(y_train)))
        for population, scores in score_populations(y_test, baseline, p99).items():
            rows.append({"seed": seed, "policy": "median_baseline", "population": population,
                         "train_rows": len(y_train), "train_excluded": 0,
                         "train_excluded_pct": 0.0, "threshold": np.nan, **scores})

        for policy, quantile in policies.items():
            threshold = np.quantile(y_train, quantile) if quantile else np.inf
            keep = y_train <= threshold
            # build_model trains on log1p(price) and returns predictions in local currency.
            model = build_model("random_forest", numeric, categorical,
                                n_estimators=args.n_estimators)
            model.fit(X_train[keep], y_train[keep])
            predicted = predict_price(model, X_test)

            for population, scores in score_populations(y_test, predicted, p99).items():
                rows.append({
                    "seed": seed, "policy": policy, "population": population,
                    "train_rows": int(keep.sum()), "train_excluded": int((~keep).sum()),
                    "train_excluded_pct": round(100 * float((~keep).mean()), 3),
                    "threshold": float(threshold) if np.isfinite(threshold) else np.nan,
                    **scores,
                })
            if repeat == 0:
                example_predictions[policy] = (y_test.copy(), predicted.copy(), p99)

        print(f"  {city} seed {seed}: test={len(y_test):,} | extreme test listings="
              f"{int((y_test > p99).sum())} | P99 cut-off={p99:,.0f}")

    return pd.DataFrame(rows), example_predictions

def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Average across splits, and compare each policy with 'full' on the SAME split.
    Comparing on the same split (a "paired" comparison) removes most of the split-to-split
    noise, so it is a fairer way to see whether trimming really changes anything.
    """
    full = results.loc[results["policy"] == "full", ["seed", "population", "mae", "rmse"]]
    full = full.rename(columns={"mae": "mae_full", "rmse": "rmse_full"})
    paired = results.merge(full, on=["seed", "population"], how="left")
    paired["mae_change_vs_full_pct"] = 100 * (paired["mae"] - paired["mae_full"]) / paired["mae_full"]
    paired["rmse_change_vs_full_pct"] = 100 * (paired["rmse"] - paired["rmse_full"]) / paired["rmse_full"]

    summary = paired.groupby(["population", "policy"], as_index=False).agg(
        seeds=("seed", "nunique"),
        test_n_mean=("n", "mean"),
        train_excluded_pct=("train_excluded_pct", "mean"),
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        r2_mean=("r2", "mean"),
        median_abs_error_mean=("median_abs_error", "mean"),
        mdape_pct_mean=("mdape_pct", "mean"),
        median_pred_to_actual_mean=("median_pred_to_actual", "mean"),
        mae_change_vs_full_pct=("mae_change_vs_full_pct", "mean"),
        rmse_change_vs_full_pct=("rmse_change_vs_full_pct", "mean"),
        seeds_with_lower_mae_than_full=("mae_change_vs_full_pct", lambda s: int((s < 0).sum())),
    )
    # Present rows in a readable order: populations, then policies.
    summary["population"] = pd.Categorical(summary["population"], populations, ordered=True)
    summary["policy"] = pd.Categorical(summary["policy"], policy_order, ordered=True)
    summary = summary.sort_values(["population", "policy"]).reset_index(drop=True)
    summary["population"] = summary["population"].astype(str)
    summary["policy"] = summary["policy"].astype(str)
    return summary.round(4)

def make_figure(summary: pd.DataFrame, example: dict, city: str, currency: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    policies = ["full", "trim_p99", "trim_p995"]
    colours = ["#4C72B0", "#DD8452", "#55A868"]

    for ax, population, title in [
        (axes[0], "ordinary", "Ordinary listings (<= training P99)"),
        (axes[1], "extreme", "Extreme listings (> training P99)"),
    ]:
        part = summary[(summary["population"] == population) & summary["policy"].isin(policies)]
        part = part.set_index("policy").loc[policies]
        ax.bar(policies, part["mae_mean"], yerr=part["mae_std"], capsize=4, color=colours)
        ax.set_title(title)
        ax.set_ylabel(f"Mean MAE ({currency}), +/- 1 std across splits")
        ax.grid(axis="y", alpha=0.25)
        if population == "ordinary":  # zoom in: the differences are small
            low, high = part["mae_mean"].min(), part["mae_mean"].max()
            pad = max((high - low) * 3, high * 0.02)
            ax.set_ylim(max(low - pad, 0), high + pad)

    actual, predicted, p99 = example["full"]
    mask = actual > p99
    if mask.any():
        low, high = actual[mask].min(), actual[mask].max() * 1.5
        axes[2].scatter(actual[mask], np.maximum(predicted[mask], 1), s=22, alpha=0.7, color=colours[0])
        axes[2].plot([low, high], [low, high], "k--", lw=1, label="perfect prediction")
        axes[2].set_xscale("log")
        axes[2].set_yscale("log")
        axes[2].legend()
    axes[2].set_xlabel(f"Actual price ({currency})")
    axes[2].set_ylabel(f"Predicted price ({currency})")
    axes[2].set_title("Extreme test listings, 'full' policy (one split)")
    axes[2].grid(alpha=0.25)

    fig.suptitle(f"{city}: does trimming extreme prices from TRAINING help?", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def run_city(city: str, args: argparse.Namespace) -> pd.DataFrame:
    slug = city_slug(city)
    data = load_city_features(city)
    currency = str(data["currency"].iloc[0])
    print(f"\n=== {city} ({currency}) | {len(data):,} listings | {data['host_id'].nunique():,} hosts "
          f"| feature set: {args.feature_set} ===")

    profile, records = profile_price_tiers(data, city)
    results, example = run_experiment(data, city, args)
    summary = summarise(results)
    summary.insert(0, "city", city)
    summary.insert(1, "currency", currency)

    profile.to_csv(report_directory / f"outlier_tier_profile_{slug}.csv", index=False)
    records.to_csv(report_directory / f"outlier_tail_records_{slug}.csv", index=False)
    results.to_csv(report_directory / f"outlier_sensitivity_{slug}_results.csv", index=False)
    summary.to_csv(report_directory / f"outlier_sensitivity_{slug}_summary.csv", index=False)
    make_figure(summary, example, city, currency, figure_directory / f"outlier_sensitivity_{slug}.png")

    show = ["population", "policy", "train_excluded_pct", "mae_mean", "rmse_mean", "r2_mean",
            "mdape_pct_mean", "median_pred_to_actual_mean", "mae_change_vs_full_pct",
            "seeds_with_lower_mae_than_full"]
    print(f"\n{city}: tier profile (descriptive, whole city)")
    print(profile.to_string(index=False))
    print(f"\n{city}: policy comparison, averaged over {args.repeats} host-grouped splits")
    print(summary[show].to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare training policies for extreme prices.")
    parser.add_argument("--city", default="Bangkok", help="City name, or 'all' for all ten cities.")
    parser.add_argument("--repeats", type=int, default=5, help="Number of host-grouped splits (default 5).")
    parser.add_argument("--feature-set", choices=["core", "enhanced"], default="enhanced",
                        help="Feature set held fixed during the experiment (default: enhanced).")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--n-estimators", type=int, default=50, help="Random Forest trees (default 50).")
    args = parser.parse_args()

    if args.repeats < 2:
        raise ValueError("Use at least 2 repeats; 5 or more is recommended.")
    if not 0.1 <= args.test_size <= 0.4:
        raise ValueError("--test-size must be between 0.10 and 0.40.")

    report_directory.mkdir(parents=True, exist_ok=True)
    figure_directory.mkdir(parents=True, exist_ok=True)

    cities = resolve_cities(args.city)
    summaries = [run_city(city, args) for city in cities]

    if len(summaries) > 1:
        combined = pd.concat(summaries, ignore_index=True)
        path = report_directory / "outlier_sensitivity_all_cities_summary.csv"
        combined.to_csv(path, index=False)
        print(f"\nCombined summary for all cities: {path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
