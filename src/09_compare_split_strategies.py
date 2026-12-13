"""Repeatedly compare random listing splits with host-grouped splits.

THE QUESTION:
    Many hosts list several properties. A random listing-level split can put one
    listing of a host in training and another in test, so the model is partly tested
    on hosts it already knows. How much does that flatter the results?

THE TEST:
    The same log1p Random Forest (Core and Enhanced feature sets) is evaluated under
    two split strategies on the same seeds:
        host_grouped   - every host's listings go entirely to train OR test (GroupShuffleSplit)
        random_listing - ordinary random split of listings
    Every test listing stays in the 'overall' metrics. The 'ordinary' (<= training P99)
    and 'extreme' (> training P99) populations are diagnostic views only, defined
    exactly as in scripts 10 and 11. No listing is removed or capped.

Run from the Project_1 folder:
    python src/09_compare_split_strategies.py               # Bangkok, 5 repeats
"""
from __future__ import annotations
import argparse
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (CORE_GROUPS, ENHANCED_GROUPS, FIGURE_DIR, REPORT_DIR, build_model,
                    city_slug, host_grouped_split, load_city_features, predict_price,
                    resolve_cities, score_populations, split_columns)

FEATURE_SETS = {"Core": CORE_GROUPS, "Enhanced": ENHANCED_GROUPS}
STRATEGIES = ["host_grouped", "random_listing"]


def split(data: pd.DataFrame, strategy: str, test_size: float, seed: int):
    if strategy == "host_grouped":
        return host_grouped_split(data, test_size, seed)
    return train_test_split(np.arange(len(data)), test_size=test_size, random_state=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare random and host-grouped validation.")
    parser.add_argument("--city", default="Bangkok", help="City to evaluate (default: Bangkok).")
    parser.add_argument("--repeats", type=int, default=5, help="Split seeds per strategy (default 5).")
    parser.add_argument("--test-size", type=float, default=0.20, help="Test fraction (default 0.20).")
    parser.add_argument("--n-estimators", type=int, default=50, help="Random Forest trees (default 50).")
    args = parser.parse_args()
    if args.repeats < 2:
        raise ValueError("Use at least 2 repeats; 5 is recommended.")
    if not 0.1 <= args.test_size <= 0.4:
        raise ValueError("--test-size must be between 0.10 and 0.40.")

    city = resolve_cities(args.city)[0]
    slug = city_slug(city)
    data = load_city_features(city)
    currency = str(data["currency"].iloc[0])
    y = data["price"].to_numpy(dtype=float)
    hosts = data["host_id"].to_numpy()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Repeated split comparison: {city} ({currency}) | {len(data):,} listings | "
          f"{data['host_id'].nunique():,} hosts | {args.repeats} repeats | {args.n_estimators} trees")

    rows: list[dict] = []
    for repeat in range(args.repeats):
        seed = 100 + repeat
        for strategy in STRATEGIES:
            train_idx, test_idx = split(data, strategy, args.test_size, seed)
            y_train, y_test = y[train_idx], y[test_idx]
            train_hosts, test_hosts = set(hosts[train_idx]), set(hosts[test_idx])
            overlap = train_hosts & test_hosts
            p99 = float(np.quantile(y_train, 0.99))
            split_info = {
                "city": city, "currency": currency, "repeat": repeat + 1, "split_seed": seed,
                "split_strategy": strategy, "train_rows": len(train_idx), "test_rows": len(test_idx),
                "test_hosts_seen_in_train_pct": round(100 * len(overlap) / len(test_hosts), 2),
                "test_listing_rows_from_seen_hosts_pct":
                    round(100 * float(np.isin(hosts[test_idx], list(train_hosts)).mean()), 2),
                "train_price_p99": p99,
            }

            predictions = {("Baseline", "Training median"):
                           np.full(len(y_test), float(np.median(y_train)))}
            for name, groups in FEATURE_SETS.items():
                numeric, categorical = split_columns(groups)
                columns = numeric + categorical
                model = build_model("random_forest", numeric, categorical,
                                    n_estimators=args.n_estimators)
                model.fit(data.iloc[train_idx][columns], y_train)
                predictions[(name, "Random Forest log1p")] = predict_price(
                    model, data.iloc[test_idx][columns])

            for (feature_set, model_name), predicted in predictions.items():
                for population, metrics in score_populations(y_test, predicted, p99).items():
                    rows.append({**split_info, "feature_set": feature_set, "model": model_name,
                                 "population": population, **metrics})
            print(f"  repeat {repeat + 1}/{args.repeats} | {strategy:14s} | test={len(y_test):5,} | "
                  f"test rows from seen hosts={split_info['test_listing_rows_from_seen_hosts_pct']:5.1f}%")

    results = pd.DataFrame(rows)
    summary = results.groupby(["split_strategy", "feature_set", "model", "population"],
                              as_index=False, sort=False).agg(
        runs=("repeat", "count"), test_n_mean=("n", "mean"),
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        r2_mean=("r2", "mean"), r2_std=("r2", "std"),
        mdape_pct_mean=("mdape_pct", "mean"),
        test_hosts_seen_in_train_pct_mean=("test_hosts_seen_in_train_pct", "mean"),
        test_listing_rows_from_seen_hosts_pct_mean=("test_listing_rows_from_seen_hosts_pct", "mean"),
    )
    results.to_csv(REPORT_DIR / f"{slug}_repeated_split_results.csv", index=False)
    summary.to_csv(REPORT_DIR / f"{slug}_repeated_split_summary.csv", index=False)

    # Overall MAE of each Random Forest under each strategy, mean +/- std across repeats.
    plot_data = summary[(summary["model"] == "Random Forest log1p")
                        & (summary["population"] == "overall")]
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{s}\n{f}" for s, f in zip(plot_data["split_strategy"], plot_data["feature_set"])]
    ax.bar(range(len(plot_data)), plot_data["mae_mean"], yerr=plot_data["mae_std"], capsize=4)
    ax.set_xticks(range(len(plot_data)), labels)
    ax.set_ylabel(f"Mean MAE ({currency}) across repeated splits")
    ax.set_title(f"{city}: random vs host-grouped evaluation")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{slug}_repeated_split_mae.png", dpi=160)
    plt.close(fig)

    notes = [
        f"REPEATED SPLIT COMPARISON: {city} ({currency})",
        f"Rows: {len(data):,}; unique hosts: {data['host_id'].nunique():,}",
        f"Repeats per strategy: {args.repeats}; test fraction requested: {args.test_size:.0%}",
        f"Random Forest trees: {args.n_estimators}; target: log1p(price); forest seed: 42",
        "Feature sets: Core and Enhanced. Baseline: training-set median.",
        "host_grouped keeps all listings from a host together; random_listing does not.",
        "Ordinary/extreme populations use the P99 of each training partition only.",
        "All test listings remain in the overall metrics. No listings were removed or capped.",
        "Compare means and standard deviations across runs; do not select a model from one split.",
    ]
    (REPORT_DIR / f"{slug}_repeated_split_notes.txt").write_text("\n".join(notes) + "\n",
                                                                  encoding="utf-8")
    show = summary[summary["population"].isin(["overall", "ordinary"])]
    print("\nSummary (mean over repeats):")
    print(show[["split_strategy", "feature_set", "population", "mae_mean", "mae_std", "rmse_mean",
                "r2_mean", "test_listing_rows_from_seen_hosts_pct_mean"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print(f"\nReports and figure saved under {REPORT_DIR.parent}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
