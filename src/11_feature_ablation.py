"""Feature ablation: which feature groups actually help predict price?

THE QUESTION
    The model can use six groups of features (FEATURE_GROUPS in common.py):
        property  (P) - property type, room type, guests, bedrooms
        location  (L) - neighbourhood, latitude, longitude
        booking   (B) - minimum nights, maximum nights, instant-bookable
        amenities (A) - amenity count and eight amenity indicators
        host      (H) - response time/rate, acceptance rate, superhost, verified, listing count
        reviews   (R) - six historical review scores
    More features do not automatically make a better model. Which groups earn their place?

THE FAIR TEST
    Only the feature columns change. Everything else is fixed: the same host-grouped
    splits as scripts 09 and 10, the same Random Forest, the same
    log1p target and the full price population (script 10's policy: nothing trimmed).

    Two designs, because groups can overlap (neighbourhood and coordinates both
    describe location) and the order in which they are added then matters:
      forward  - start from property only and add one group at a time:
                 P -> P+L -> P+L+B -> P+L+B+A (= Core) -> +H -> +R (= all six).
                 "Does this group add anything on top of the groups before it?"
      drop_one - start from all six groups and remove one at a time.
                 "Does the model lose anything without this group, given all the others?"

    Comparisons are PAIRED: two feature sets are compared on the same split, so the
    large split-to-split noise cancels out. 'gain_pct' is how much lower the MAE is WITH
    the group than without it (positive = the group helps), and 'splits_helped' counts
    the splits in which it helped.

REVIEW SCORES: AN EXTRA CHECK
    Review scores exist only for listings that guests have already reviewed, and the
    data has no price-snapshot date, so the timing of the scores relative to the price
    cannot be proven. Test listings WITH and WITHOUT review scores are therefore also
    scored separately ('reviewed' and 'unreviewed' populations).

DECISION RULE (written down before the results were seen)
    Keep a group if removing it from the full set raises MAE on average and in most
    splits. Review scores must also help the reviewed listings, because of the extra
    availability and timing concern.

Run from the Project_1 folder:
    python src/11_feature_ablation.py                         # Bangkok, 5 splits (~5 min)
    python src/11_feature_ablation.py --city all --repeats 3 --n-estimators 30 --design drop_one
                                                              # all cities (~20 min); writes only
                                                              # feature_ablation_all_cities_* files
"""
from __future__ import annotations
import argparse
import sys
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (FIGURE_DIR, GROUP_NAMES, REPORT_DIR, build_model, city_slug, error_metrics,
                    host_grouped_split, load_city_features, predict_price, resolve_cities,
                    score_populations, split_columns)

INITIALS = {"property": "P", "location": "L", "booking": "B",
            "amenities": "A", "host": "H", "reviews": "R"}
BASELINE = "baseline"
EXTRA_POPULATIONS = ["reviewed", "unreviewed"]


def label(groups: list[str]) -> str:
    """['property', 'location'] -> 'P+L' (always in the canonical group order)."""
    return "+".join(INITIALS[group] for group in GROUP_NAMES if group in groups)

ALL_SIX = label(GROUP_NAMES)

def comparisons(design: str) -> list[tuple[str, str, str, str]]:
    """Every (design, group, config_without_group, config_with_group) pair to compare."""
    pairs = []
    if design == "both":
        pairs.append(("forward", "property", BASELINE, label(GROUP_NAMES[:1])))
        for k in range(1, len(GROUP_NAMES)):
            pairs.append(("forward", GROUP_NAMES[k], label(GROUP_NAMES[:k]),
                          label(GROUP_NAMES[:k + 1])))
    for group in GROUP_NAMES:
        without = [g for g in GROUP_NAMES if g != group]
        pairs.append(("drop_one", group, label(without), ALL_SIX))
    return pairs

def configs(design: str) -> dict[str, list[str]]:
    """Unique feature sets needed by the chosen design: label -> groups."""
    needed: dict[str, list[str]] = {}
    for _, _, without, with_group in comparisons(design):
        for name in (without, with_group):
            if name != BASELINE:
                needed.setdefault(name, [g for g in GROUP_NAMES if INITIALS[g] in name.split("+")])
    return needed

def run_city(city: str, args: argparse.Namespace) -> pd.DataFrame:
    data = load_city_features(city)
    currency = str(data["currency"].iloc[0])
    y = data["price"].to_numpy(dtype=float)
    reviewed = data["review_scores_rating"].notna().to_numpy()
    feature_sets = configs(args.design)
    print(f"\n=== {city} ({currency}) | {len(data):,} listings | "
          f"{100 * reviewed.mean():.1f}% have review scores | {len(feature_sets)} feature sets ===")

    rows: list[dict] = []
    for repeat in range(args.repeats):
        seed = 100 + repeat  # same seeds as scripts 09 and 10
        train_idx, test_idx = host_grouped_split(data, args.test_size, seed)
        y_train, y_test = y[train_idx], y[test_idx]
        p99 = float(np.quantile(y_train, 0.99))
        test_reviewed = reviewed[test_idx]

        def record(config: str, groups: str, n_columns: int, predicted: np.ndarray) -> None:
            scores = score_populations(y_test, predicted, p99)
            scores["reviewed"] = error_metrics(y_test[test_reviewed], predicted[test_reviewed])
            scores["unreviewed"] = error_metrics(y_test[~test_reviewed], predicted[~test_reviewed])
            for population, metrics in scores.items():
                rows.append({"city": city, "currency": currency, "seed": seed, "config": config,
                             "groups": groups, "n_columns": n_columns,
                             "population": population, **metrics})

        record(BASELINE, "training median", 0, np.full(len(y_test), float(np.median(y_train))))

        started = time.time()
        for name, groups in feature_sets.items():
            numeric, categorical = split_columns(groups)
            columns = numeric + categorical
            model = build_model("random_forest", numeric, categorical,
                                n_estimators=args.n_estimators)
            model.fit(data.iloc[train_idx][columns], y_train)
            predicted = predict_price(model, data.iloc[test_idx][columns])
            record(name, ", ".join(groups), len(columns), predicted)
        print(f"  seed {seed}: {len(y_test):,} test listings, P99 cut-off {p99:,.0f} {currency}, "
              f"{time.time() - started:.0f}s")
    return pd.DataFrame(rows)

def group_effects(results: pd.DataFrame, design: str) -> pd.DataFrame:
    """Paired gain from each group: positive gain_pct = MAE is lower WITH the group."""
    mae = results.pivot_table(index=["seed", "population"], columns="config", values="mae")
    city, currency = results["city"].iloc[0], results["currency"].iloc[0]
    rows = []
    for design_name, group, without, with_group in comparisons(design):
        paired = mae[[without, with_group]].dropna()
        for population, part in paired.groupby(level="population"):
            gain = 100 * (part[without] - part[with_group]) / part[without]
            rows.append({
                "city": city, "currency": currency, "design": design_name, "group": group,
                "population": population, "config_without": without, "config_with": with_group,
                "mae_without": part[without].mean(), "mae_with": part[with_group].mean(),
                "gain_pct_mean": gain.mean(), "gain_pct_std": gain.std(),
                "splits": len(gain), "splits_helped": int((gain > 0).sum()),
            })
    return pd.DataFrame(rows)

def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Average every feature set over the splits, with its paired change versus all six groups."""
    full = results.loc[results["config"] == ALL_SIX, ["seed", "population", "mae"]]
    paired = results.merge(full.rename(columns={"mae": "mae_all_six"}), on=["seed", "population"])
    paired["mae_change_vs_all_six_pct"] = 100 * (paired["mae"] / paired["mae_all_six"] - 1)
    summary = paired.groupby(["city", "currency", "population", "config", "groups"],
                             as_index=False).agg(
        n_columns=("n_columns", "first"), splits=("seed", "nunique"), test_n_mean=("n", "mean"),
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), r2_mean=("r2", "mean"),
        mdape_pct_mean=("mdape_pct", "mean"),
        median_pred_to_actual_mean=("median_pred_to_actual", "mean"),
        mae_change_vs_all_six_pct=("mae_change_vs_all_six_pct", "mean"),
        splits_better_than_all_six=("mae_change_vs_all_six_pct", lambda s: int((s < 0).sum())),
    )
    return summary.sort_values(["population", "mae_mean"]).round(4)

def make_city_figure(effects: pd.DataFrame, summary: pd.DataFrame, city: str, currency: str,
                     path) -> None:
    has_forward = (effects["design"] == "forward").any()
    fig, axes = plt.subplots(1, 2 if has_forward else 1, figsize=(15 if has_forward else 8, 5),
                             squeeze=False)
    colours = {"overall": "#4C72B0", "ordinary": "#DD8452"}

    if has_forward:
        ax = axes[0][0]
        path_configs = [BASELINE] + [label(GROUP_NAMES[:k]) for k in range(1, len(GROUP_NAMES) + 1)]
        for population, colour in colours.items():
            part = summary[summary["population"] == population].set_index("config")
            ax.plot(path_configs, part.loc[path_configs, "mae_mean"], marker="o", color=colour,
                    label=f"{population} listings")
        ax.set_title("Forward path: add one group at a time")
        ax.set_ylabel(f"Mean MAE ({currency}) over splits")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.25)
        ax.legend()

    ax = axes[0][-1]
    drop = effects[effects["design"] == "drop_one"]
    x = np.arange(len(GROUP_NAMES))
    for offset, (population, colour) in zip([-0.2, 0.2], colours.items()):
        part = drop[drop["population"] == population].set_index("group").loc[GROUP_NAMES]
        ax.bar(x + offset, part["gain_pct_mean"], width=0.4, yerr=part["gain_pct_std"],
               capsize=3, color=colour, label=f"{population} listings")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, GROUP_NAMES)
    ax.set_ylabel("MAE increase when the group is removed (%)\n(above 0 = the group helps)")
    ax.set_title("Drop-one: remove one group from all six")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.suptitle(f"{city}: feature-group ablation (paired host-grouped splits)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def make_all_cities_figure(effects: pd.DataFrame, path) -> None:
    drop = effects[effects["design"] == "drop_one"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, population in zip(axes, ["overall", "ordinary"]):
        table = drop[drop["population"] == population].pivot(
            index="city", columns="group", values="gain_pct_mean")[GROUP_NAMES]
        limit = max(1.0, float(np.nanmax(np.abs(table.to_numpy()))))
        image = ax.imshow(table.to_numpy(), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(GROUP_NAMES)), GROUP_NAMES, rotation=30)
        ax.set_yticks(range(len(table)), table.index)
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                ax.text(j, i, f"{table.iat[i, j]:+.1f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"{population} listings")
        fig.colorbar(image, ax=ax, label="MAE increase when removed (%)")
    fig.suptitle("Drop-one ablation across cities (blue = the group helps, red = it hurts)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_effects(effects: pd.DataFrame) -> None:
    show = effects[effects["population"].isin(["overall", "ordinary", "reviewed", "unreviewed"])]
    table = show.pivot_table(index=["design", "group"], columns="population",
                             values="gain_pct_mean", sort=False)
    helped = show.pivot_table(index=["design", "group"], columns="population",
                              values="splits_helped", sort=False)
    splits = int(show["splits"].max())
    text = table.round(2).astype(str) + "% (" + helped.astype(int).astype(str) + f"/{splits})"
    print("\nGain from each group: % lower MAE WITH the group (splits in which it helped)")
    print(text.to_string())

def main() -> None:
    parser = argparse.ArgumentParser(description="Feature-group ablation on host-grouped splits.")
    parser.add_argument("--city", default="Bangkok", help="City name, or 'all'.")
    parser.add_argument("--repeats", type=int, default=5, help="Host-grouped splits (default 5).")
    parser.add_argument("--n-estimators", type=int, default=50, help="Random Forest trees (default 50).")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--design", choices=["both", "drop_one"], default="both",
                        help="'both' = forward path and drop-one (11 feature sets); "
                             "'drop_one' = drop-one only (7 sets, faster for --city all).")
    args = parser.parse_args()
    if args.repeats < 2:
        raise ValueError("Use at least 2 repeats; paired comparisons need several splits.")
    if not 0.1 <= args.test_size <= 0.4:
        raise ValueError("--test-size must be between 0.10 and 0.40.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    cities = resolve_cities(args.city)

    # A single-city run writes feature_ablation_<city>_*.csv. A multi-city run writes only
    # feature_ablation_all_cities_*.csv, so it never overwrites a detailed single-city run.
    all_results, all_summaries, all_effects = [], [], []
    for city in cities:
        results = run_city(city, args)
        effects = group_effects(results, args.design)
        summary = summarise(results)
        print_effects(effects)
        overall = summary[summary["population"] == "overall"]
        print("\nMean overall MAE by feature set (lower is better):")
        print(overall[["config", "n_columns", "mae_mean", "mae_std", "rmse_mean", "r2_mean",
                       "mdape_pct_mean", "mae_change_vs_all_six_pct",
                       "splits_better_than_all_six"]].to_string(index=False))
        all_results.append(results)
        all_summaries.append(summary)
        all_effects.append(effects)

    if len(cities) == 1:
        slug = city_slug(cities[0])
        results, summary, effects = all_results[0], all_summaries[0], all_effects[0]
        results.to_csv(REPORT_DIR / f"feature_ablation_{slug}_results.csv", index=False)
        summary.to_csv(REPORT_DIR / f"feature_ablation_{slug}_summary.csv", index=False)
        effects.round(4).to_csv(REPORT_DIR / f"feature_ablation_{slug}_group_effects.csv", index=False)
        make_city_figure(effects, summary, cities[0], str(results["currency"].iloc[0]),
                         FIGURE_DIR / f"feature_ablation_{slug}.png")
    else:
        pd.concat(all_results, ignore_index=True).to_csv(
            REPORT_DIR / "feature_ablation_all_cities_results.csv", index=False)
        pd.concat(all_summaries, ignore_index=True).to_csv(
            REPORT_DIR / "feature_ablation_all_cities_summary.csv", index=False)
        combined = pd.concat(all_effects, ignore_index=True)
        combined.round(4).to_csv(REPORT_DIR / "feature_ablation_all_cities_group_effects.csv",
                                 index=False)
        make_all_cities_figure(combined, FIGURE_DIR / "feature_ablation_all_cities.png")
        drop = combined[(combined["design"] == "drop_one")
                        & combined["population"].isin(["overall", "ordinary"])]
        votes = drop.assign(helps=drop["gain_pct_mean"] > 0).pivot_table(
            index="group", columns="population", values="helps", aggfunc="sum").loc[GROUP_NAMES]
        print("\nCities (out of", len(cities), ") in which removing the group raised mean MAE:")
        print(votes.astype(int).to_string())
    print(f"\nReports: {REPORT_DIR}\nFigures: {FIGURE_DIR}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise