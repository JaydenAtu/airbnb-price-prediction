"""Which inputs does each saved model rely on?  (permutation importance on test hosts)

THE METHOD
    Take the saved model and its held-out test listings. Shuffle one input (or one whole
    feature group) across the test rows, so it no longer matches its listing, and predict
    again. If the MAE rises a lot, the model relies on that input; if it barely moves,
    the model does not need it. Each shuffle is repeated with different random orders
    and averaged.

    Feature GROUPS are shuffled as a block (e.g. neighbourhood, latitude and longitude
    together), which matches the groups used in the ablation (script 11).

HOW THIS DIFFERS FROM THE ABLATION
    The ablation retrained the model WITHOUT a group: "could the model do as well
    without it?". Permutation asks what THIS trained model uses. When inputs overlap,
    shuffling one of them can look unimportant because its partner still carries the
    information: shuffling neighbourhood alone hurts little while the coordinates remain.

    Importance describes the model's behaviour. It is association, not causation: it
    does not show that adding a pool would raise a listing's price.

Run from the Project_1 folder, after script 12 (about 2 minutes for all cities):
    python src/14_feature_importance.py
"""
from __future__ import annotations
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CITIES, FEATURE_GROUPS, FIGURE_DIR, REPORT_DIR, city_slug,
                    load_city_features, predict_price)
from predict import load_city_model

GROUP_REPEATS = 5
FEATURE_REPEATS = 3


def permutation_increase(model, X: pd.DataFrame, y: np.ndarray, blocks: dict[str, list[str]],
                         repeats: int, seed: int = 0) -> pd.DataFrame:
    """For each block of columns: % increase in MAE when the block is shuffled together."""
    rng = np.random.default_rng(seed)
    base_mae = float(np.mean(np.abs(predict_price(model, X) - y)))
    rows = []
    for name, columns in blocks.items():
        increases = []
        for _ in range(repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))      # one order for the whole block
            for column in columns:               # column by column keeps each column's type
                shuffled[column] = X[column].to_numpy()[order]
            mae = float(np.mean(np.abs(predict_price(model, shuffled) - y)))
            increases.append(100 * (mae / base_mae - 1))
        rows.append({"name": name, "columns": ", ".join(columns), "base_mae": base_mae,
                     "mae_increase_pct_mean": float(np.mean(increases)),
                     "mae_increase_pct_std": float(np.std(increases, ddof=1)),
                     "repeats": repeats})
    return pd.DataFrame(rows)


def run_city(city: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    model, metadata = load_city_model(city)
    columns = metadata["numeric_features"] + metadata["categorical_features"]
    test_ids = pd.read_csv(REPORT_DIR / "final_models" / f"{city_slug(city)}_test_predictions.csv",
                           usecols=["listing_id"])["listing_id"]
    data = load_city_features(city)
    test = data[data["listing_id"].isin(test_ids)]
    X, y = test[columns].reset_index(drop=True), test["price"].to_numpy(dtype=float)

    groups = {group: FEATURE_GROUPS[group] for group in metadata["feature_groups"]}
    group_table = permutation_increase(model, X, y, groups, GROUP_REPEATS)
    feature_table = permutation_increase(model, X, y, {c: [c] for c in columns}, FEATURE_REPEATS)
    for table, level in [(group_table, "group"), (feature_table, "feature")]:
        table.insert(0, "city", city)
        table.insert(1, "currency", metadata["currency"])
        table.insert(2, "model_type", metadata["model_type"])
        table.insert(3, "level", level)
    print(f"{city:15s} ({metadata['model_type']}): " + ", ".join(
        f"{r.name} {r.mae_increase_pct_mean:+.1f}%" for r in group_table.itertuples()))
    return group_table, feature_table.sort_values("mae_increase_pct_mean", ascending=False)


def make_figures(groups: pd.DataFrame, features: pd.DataFrame) -> None:
    cities = [c for c in CITIES if c in set(groups["city"])]
    order = [g for g in FEATURE_GROUPS if g in set(groups["name"])]

    table = groups.pivot(index="city", columns="name", values="mae_increase_pct_mean").loc[cities, order]
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(len(cities)), cities)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.iat[i, j]:.0f}%", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, label="MAE increase when the group is shuffled (%)")
    ax.set_title("What each city's model relies on (permutation importance, test hosts)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_importance_groups.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(22, 9), squeeze=False)
    for ax, city in zip(axes.ravel(), cities):
        top = features[features["city"] == city].nlargest(8, "mae_increase_pct_mean")[::-1]
        ax.barh(top["name"], top["mae_increase_pct_mean"], xerr=top["mae_increase_pct_std"],
                color="#4C72B0")
        ax.set_title(city)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.25)
    for ax in axes.ravel()[len(cities):]:
        ax.set_visible(False)
    fig.supxlabel("MAE increase when the single input is shuffled (%)")
    fig.suptitle("Top eight individual inputs per city", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_importance_top_features.png", dpi=130)
    plt.close(fig)


def main() -> None:
    group_tables, feature_tables = [], []
    for city in CITIES:
        try:
            group_table, feature_table = run_city(city)
        except FileNotFoundError as exc:
            print(f"Skipping {city}: {exc}")
            continue
        group_tables.append(group_table)
        feature_tables.append(feature_table)
    if not group_tables:
        raise FileNotFoundError("No saved models found. Run src/12_train_final_models.py first.")

    groups = pd.concat(group_tables, ignore_index=True)
    features = pd.concat(feature_tables, ignore_index=True)
    groups.round(4).to_csv(REPORT_DIR / "feature_importance_groups_all_cities.csv", index=False)
    features.round(4).to_csv(REPORT_DIR / "feature_importance_features_all_cities.csv", index=False)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    make_figures(groups, features)

    print("\nMAE increase (%) when each feature group is shuffled:")
    print(groups.pivot(index="city", columns="name", values="mae_increase_pct_mean")
          .round(1).to_string())
    top = (features.sort_values(["city", "mae_increase_pct_mean"], ascending=[True, False])
           .groupby("city", sort=False).head(5))
    print("\nTop five individual inputs per city:")
    print(top[["city", "name", "mae_increase_pct_mean"]].round(1).to_string(index=False))
    print(f"\nReports: {REPORT_DIR}\nFigures: {FIGURE_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
