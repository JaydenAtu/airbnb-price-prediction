"""Train, compare and save the final price model for each of the ten cities.

THE DESIGN (one city at a time; prices stay in the city's local currency)
  1. Hold out 20% of HOSTS as the final test set (host-grouped split, seed 2026,
     a seed that none of the experiments in scripts 09-11 used).
  2. On the training hosts, compare four approaches with 5-fold host-grouped
     cross-validation (GroupKFold, so a host never appears in both the fitting and
     the validation folds):
        median_baseline         - always predict the training median price
        ridge                   - regularised linear regression
        random_forest           - average of many deep decision trees
        hist_gradient_boosting  - decision trees built one after another, each
                                  correcting the errors of the previous ones
     The three models learn log(1 + price), use the final feature set chosen from
     the ablation (FINAL_FEATURE_GROUPS in common.py), keep every valid price
     (script 10's policy) and fit their preprocessing on training rows only.
  3. For each city, select the approach with the lowest mean cross-validated MAE.
     The test hosts play no part in that choice.
  4. Refit every approach on all training hosts and score each ONCE on the test hosts.
  5. Save the selected model with its metadata (features, metrics, valid input ranges)
     and the test predictions used by scripts 13 and 14.

OVERFITTING AND UNDERFITTING
  For each approach the script records the MAE on the rows it was fitted on next to
  the cross-validated MAE. Much better on its own training rows than on unseen hosts
  means overfitting; poor on both means underfitting. For gradient boosting it also
  records the error after every 25 boosting rounds, which shows whether more rounds
  still help unseen hosts or only memorise the training rows.

Run from the Project_1 folder (about 15 minutes for all ten cities on a 2-core laptop):
    python src/12_train_final_models.py
    python src/12_train_final_models.py --city Bangkok      # one city only
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import date
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold

from common import (CITIES, FIGURE_DIR, FINAL_CATEGORICAL, FINAL_FEATURE_GROUPS, FINAL_NUMERIC,
                    FINAL_SPLIT_SEED, FINAL_TEST_SIZE, HIST_GRADIENT_BOOSTING_SETTINGS,
                    MODEL_DIR, RANDOM_FOREST_SETTINGS, REPORT_DIR, RIDGE_SETTINGS,
                    build_input_profile, build_model, city_slug, host_grouped_split,
                    load_city_features, predict_price, resolve_cities, score_populations)

MODELS = ["ridge", "random_forest", "hist_gradient_boosting"]
BASELINE = "median_baseline"
CURVE_EVERY = 25          # record gradient-boosting error every 25 rounds
FINAL_DIR = REPORT_DIR / "final_models"   # per-city result files live here
DESCRIPTIVE_COLUMNS = ["room_type", "property_type", "neighbourhood", "accommodates", "bedrooms"]


def model_settings(kind: str, args: argparse.Namespace) -> dict:
    """The settings used for each approach (defaults live in common.py)."""
    if kind == "random_forest":
        return {**RANDOM_FOREST_SETTINGS, "n_estimators": args.rf_trees}
    if kind == "hist_gradient_boosting":
        return dict(HIST_GRADIENT_BOOSTING_SETTINGS)
    return dict(RIDGE_SETTINGS)


def boosting_curve(model, X_fit, y_fit, X_val, y_val) -> list[dict]:
    """MAE on fitting and validation rows after every CURVE_EVERY boosting rounds."""
    pipeline = model.regressor_                      # the fitted preprocessing + booster
    preprocess, booster = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]
    rows = []
    for part, X, y in [("train", X_fit, y_fit), ("validation", X_val, y_val)]:
        transformed = preprocess.transform(X)
        for rounds, log_prediction in enumerate(booster.staged_predict(transformed), start=1):
            if rounds % CURVE_EVERY == 0:
                predicted = np.maximum(np.expm1(log_prediction), 0.0)
                rows.append({"rounds": rounds, "part": part,
                             "mae": float(np.mean(np.abs(predicted - y)))})
    return rows


def cross_validate(train: pd.DataFrame, columns: list[str], args: argparse.Namespace,
                   city: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """5-fold host-grouped CV on the training hosts: fold scores and the boosting curve."""
    y = train["price"].to_numpy(dtype=float)
    folds = GroupKFold(n_splits=args.folds).split(train, groups=train["host_id"])
    rows, curve = [], []
    for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
        X_fit, X_val = train.iloc[fit_idx][columns], train.iloc[val_idx][columns]
        y_fit, y_val = y[fit_idx], y[val_idx]
        p99 = float(np.quantile(y_fit, 0.99))       # from the fitting folds only

        predictions = {BASELINE: (np.full(len(y_val), np.median(y_fit)),
                                  np.full(len(y_fit), np.median(y_fit)))}
        for kind in MODELS:
            model = build_model(kind, FINAL_NUMERIC, FINAL_CATEGORICAL, **model_settings(kind, args))
            model.fit(X_fit, y_fit)
            predictions[kind] = (predict_price(model, X_val), predict_price(model, X_fit))
            if kind == "hist_gradient_boosting":
                for row in boosting_curve(model, X_fit, y_fit, X_val, y_val):
                    curve.append({"city": city, "fold": fold, **row})

        for kind, (val_pred, fit_pred) in predictions.items():
            train_mae = float(np.mean(np.abs(fit_pred - y_fit)))
            for population, metrics in score_populations(y_val, val_pred, p99).items():
                rows.append({"city": city, "fold": fold, "model": kind, "population": population,
                             "train_mae": train_mae, **metrics})
        print(f"    fold {fold}/{args.folds} done")
    return pd.DataFrame(rows), pd.DataFrame(curve)


def summarise_cv(cv_folds: pd.DataFrame) -> pd.DataFrame:
    overall = cv_folds[cv_folds["population"] == "overall"]
    summary = overall.groupby(["city", "model"], as_index=False, sort=False).agg(
        cv_mae_mean=("mae", "mean"), cv_mae_std=("mae", "std"),
        cv_rmse_mean=("rmse", "mean"), cv_r2_mean=("r2", "mean"),
        cv_mdape_pct_mean=("mdape_pct", "mean"), train_mae_mean=("train_mae", "mean"),
    )
    ordinary = cv_folds[cv_folds["population"] == "ordinary"].groupby("model")["mae"].mean()
    summary["cv_ordinary_mae_mean"] = summary["model"].map(ordinary)
    # How much worse a model is on unseen hosts than on its own training rows.
    summary["cv_to_train_mae_ratio"] = summary["cv_mae_mean"] / summary["train_mae_mean"]
    baseline_mae = summary.loc[summary["model"] == BASELINE, "cv_mae_mean"].iloc[0]
    summary["cv_mae_vs_baseline_pct"] = 100 * (summary["cv_mae_mean"] / baseline_mae - 1)
    candidates = summary[summary["model"] != BASELINE]
    summary["selected"] = summary["model"].eq(candidates.loc[candidates["cv_mae_mean"].idxmin(), "model"])
    return summary


def run_city(city: str, args: argparse.Namespace) -> None:
    started = time.time()
    slug = city_slug(city)
    data = load_city_features(city)
    currency = str(data["currency"].iloc[0])
    columns = FINAL_NUMERIC + FINAL_CATEGORICAL
    train_idx, test_idx = host_grouped_split(data, FINAL_TEST_SIZE, FINAL_SPLIT_SEED)
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    y_train, y_test = train["price"].to_numpy(float), test["price"].to_numpy(float)
    p99 = float(np.quantile(y_train, 0.99))
    print(f"\n=== {city} ({currency}) | train {len(train):,} listings / "
          f"{train['host_id'].nunique():,} hosts | test {len(test):,} listings / "
          f"{test['host_id'].nunique():,} hosts ===")

    # Steps 2-3: cross-validation on training hosts, then choose by CV MAE.
    cv_folds, curve = cross_validate(train, columns, args, city)
    cv_summary = summarise_cv(cv_folds)
    selected = cv_summary.loc[cv_summary["selected"], "model"].iloc[0]

    # Step 4: refit on all training hosts, score once on the test hosts.
    predictions = pd.DataFrame({"listing_id": test["listing_id"].to_numpy(),
                                "actual_price": y_test})
    for column in DESCRIPTIVE_COLUMNS:
        predictions[column] = test[column].to_numpy()
    predictions["has_review_scores"] = test["review_scores_rating"].notna().to_numpy()
    predictions["price_band"] = np.where(y_test > p99, "extreme", "ordinary")
    predictions[f"pred_{BASELINE}"] = float(np.median(y_train))

    test_rows, fitted = [], {}
    for kind in MODELS:
        model = build_model(kind, FINAL_NUMERIC, FINAL_CATEGORICAL, **model_settings(kind, args))
        model.fit(train[columns], y_train)
        fitted[kind] = model
        predictions[f"pred_{kind}"] = predict_price(model, test[columns])
        train_mae = float(np.mean(np.abs(predict_price(model, train[columns]) - y_train)))
        for population, metrics in score_populations(
                y_test, predictions[f"pred_{kind}"].to_numpy(), p99).items():
            test_rows.append({"city": city, "currency": currency, "model": kind,
                              "population": population, "train_mae_in_sample": train_mae,
                              **metrics})
    for population, metrics in score_populations(
            y_test, predictions[f"pred_{BASELINE}"].to_numpy(), p99).items():
        test_rows.append({"city": city, "currency": currency, "model": BASELINE,
                          "population": population, "train_mae_in_sample": np.nan, **metrics})
    test_results = pd.DataFrame(test_rows)
    test_results["selected"] = test_results["model"].eq(selected)
    predictions["predicted_price"] = predictions[f"pred_{selected}"]
    predictions["selected_model"] = selected

    # Step 5: save the selected model and everything needed to use and audit it.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{slug}_price_model.joblib"
    joblib.dump(fitted[selected], model_path, compress=3)

    def test_metric(model_name: str, population: str, metric: str) -> float:
        row = test_results[(test_results["model"] == model_name)
                           & (test_results["population"] == population)]
        return float(row[metric].iloc[0]) if len(row) else float("nan")

    metadata = {
        "city": city, "currency": currency,
        "prediction": f"advertised listing price in {currency} (local currency, not converted)",
        "model_type": selected, "model_settings": model_settings(selected, args),
        "target_transform": "trained on log(1 + price); predictions are converted back to price",
        "feature_groups": FINAL_FEATURE_GROUPS,
        "numeric_features": FINAL_NUMERIC, "categorical_features": FINAL_CATEGORICAL,
        "trained_on": "training hosts of the final host-grouped split",
        "split_seed": FINAL_SPLIT_SEED, "test_size": FINAL_TEST_SIZE,
        "train_listings": int(len(train)), "train_hosts": int(train["host_id"].nunique()),
        "test_listings": int(len(test)), "test_hosts": int(test["host_id"].nunique()),
        "training_price_p99": p99, "training_median_price": float(np.median(y_train)),
        "cv_mae_mean": float(cv_summary.loc[cv_summary["selected"], "cv_mae_mean"].iloc[0]),
        "test_mae": test_metric(selected, "overall", "mae"),
        "test_rmse": test_metric(selected, "overall", "rmse"),
        "test_r2": test_metric(selected, "overall", "r2"),
        "test_mdape_pct": test_metric(selected, "overall", "mdape_pct"),
        "test_ordinary_mae": test_metric(selected, "ordinary", "mae"),
        "baseline_test_mae": test_metric(BASELINE, "overall", "mae"),
        "input_profile": build_input_profile(train, FINAL_NUMERIC, FINAL_CATEGORICAL),
        "sklearn_version": sklearn.__version__, "created": date.today().isoformat(),
    }
    (MODEL_DIR / f"{slug}_price_model.json").write_text(json.dumps(metadata, indent=2),
                                                         encoding="utf-8")

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    cv_folds.to_csv(FINAL_DIR / f"{slug}_cv_folds.csv", index=False)
    cv_summary.round(4).to_csv(FINAL_DIR / f"{slug}_cv_summary.csv", index=False)
    test_results.round(4).to_csv(FINAL_DIR / f"{slug}_test_results.csv", index=False)
    curve.to_csv(FINAL_DIR / f"{slug}_boosting_curve.csv", index=False)
    predictions.to_csv(FINAL_DIR / f"{slug}_test_predictions.csv", index=False)

    show = cv_summary[["model", "cv_mae_mean", "cv_mae_std", "train_mae_mean",
                       "cv_to_train_mae_ratio", "cv_mae_vs_baseline_pct", "selected"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print(f"  selected: {selected} | test MAE {metadata['test_mae']:,.2f} {currency} "
          f"(baseline {metadata['baseline_test_mae']:,.2f}) | test MdAPE "
          f"{metadata['test_mdape_pct']:.1f}% | {time.time() - started:.0f}s")


def combine_results() -> dict[str, pd.DataFrame]:
    """Stack the per-city files of every city trained so far into all-city tables."""
    tables = {}
    for name in ["cv_summary", "test_results", "boosting_curve"]:
        parts = [pd.read_csv(path) for city in CITIES
                 if (path := FINAL_DIR / f"{city_slug(city)}_{name}.csv").exists()]
        if parts:
            tables[name] = pd.concat(parts, ignore_index=True)
            tables[name].to_csv(REPORT_DIR / f"final_model_{name}_all_cities.csv", index=False)

    test = tables["test_results"]
    overall = test[test["population"] == "overall"]
    ordinary = test[test["population"] == "ordinary"].set_index(["city", "model"])
    chosen = overall[overall["selected"]].set_index("city")
    baseline = overall[overall["model"] == BASELINE].set_index("city")
    selection = pd.DataFrame({
        "currency": chosen["currency"], "selected_model": chosen["model"],
        "test_listings": chosen["n"].astype(int),
        "baseline_mae": baseline["mae"], "model_mae": chosen["mae"],
        "mae_improvement_vs_baseline_pct": 100 * (1 - chosen["mae"] / baseline["mae"]),
        "model_rmse": chosen["rmse"], "model_r2": chosen["r2"],
        "model_mdape_pct": chosen["mdape_pct"],
        "median_pred_to_actual": chosen["median_pred_to_actual"],
        "ordinary_mae": [ordinary.loc[(c, m), "mae"] for c, m in chosen["model"].items()],
        "ordinary_r2": [ordinary.loc[(c, m), "r2"] for c, m in chosen["model"].items()],
    }).reset_index()
    selection.round(4).to_csv(REPORT_DIR / "final_model_selection_by_city.csv", index=False)
    tables["selection"] = selection
    return tables


def make_figures(tables: dict[str, pd.DataFrame]) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    colours = {"ridge": "#8172B3", "random_forest": "#4C72B0", "hist_gradient_boosting": "#55A868"}
    test = tables["test_results"]
    overall = test[test["population"] == "overall"]
    cities = [c for c in CITIES if c in set(overall["city"])]

    # 1. Test MAE relative to the median baseline (scale-free, so cities can sit side by side).
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(cities))
    for i, kind in enumerate(MODELS):
        values = []
        for city in cities:
            part = overall[overall["city"] == city].set_index("model")
            values.append(100 * (1 - part.loc[kind, "mae"] / part.loc[BASELINE, "mae"]))
        ax.bar(x + (i - 1) * 0.27, values, width=0.27, color=colours[kind], label=kind)
    chosen = overall[overall["selected"]].set_index("city")
    for j, city in enumerate(cities):
        i = MODELS.index(chosen.loc[city, "model"])
        part = overall[overall["city"] == city].set_index("model")
        value = 100 * (1 - part.loc[chosen.loc[city, "model"], "mae"] / part.loc[BASELINE, "mae"])
        ax.text(j + (i - 1) * 0.27, value + 0.6, "*", ha="center", fontsize=14)
    ax.set_xticks(x, cities, rotation=25)
    ax.set_ylabel("Test MAE reduction vs median baseline (%)")
    ax.set_title("Final models on unseen test hosts (* = chosen by cross-validation)")
    ax.axhline(0, color="black", lw=0.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "final_model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Overfitting check: training-row MAE vs cross-validated MAE, relative to the baseline.
    cv = tables["cv_summary"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, kind in zip(axes, MODELS):
        part = cv[cv["model"] == kind].set_index("city").loc[cities]
        base = cv[cv["model"] == BASELINE].set_index("city").loc[cities, "cv_mae_mean"]
        ax.bar(x - 0.2, 100 * part["train_mae_mean"] / base, width=0.4, label="rows it was fitted on",
               color="#C9C9C9")
        ax.bar(x + 0.2, 100 * part["cv_mae_mean"] / base, width=0.4, label="unseen hosts (CV)",
               color=colours[kind])
        ax.set_xticks(x, cities, rotation=60)
        ax.set_title(kind)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("MAE as % of the baseline's CV MAE")
    axes[0].legend()
    fig.suptitle("Overfitting check: error on training rows vs error on unseen hosts", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "final_model_overfitting_check.png", dpi=150)
    plt.close(fig)

    # 3. Gradient-boosting rounds: where does extra training stop helping unseen hosts?
    curve = tables.get("boosting_curve")
    if curve is not None and len(curve):
        fig, axes = plt.subplots(2, 5, figsize=(18, 7), squeeze=False)
        for ax, city in zip(axes.ravel(), cities):
            part = curve[curve["city"] == city].groupby(["part", "rounds"])["mae"].mean()
            base = part.loc["validation"].min()
            for name, style in [("train", "--"), ("validation", "-")]:
                ax.plot(part.loc[name].index, 100 * part.loc[name] / base, style, label=name)
            ax.set_title(city)
            ax.grid(alpha=0.25)
        for ax in axes.ravel()[len(cities):]:
            ax.set_visible(False)
        axes[0][0].legend()
        fig.supxlabel("Boosting rounds")
        fig.supylabel("MAE as % of the lowest validation MAE")
        fig.suptitle("Gradient boosting: training error keeps falling; validation error levels off",
                     fontsize=13)
        fig.tight_layout(rect=(0.015, 0, 1, 1))     # leave room for the shared y label
        fig.savefig(FIGURE_DIR / "final_model_boosting_rounds.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare the final city models.")
    parser.add_argument("--city", default="all", help="City name or 'all' (default: all).")
    parser.add_argument("--folds", type=int, default=5, help="Grouped CV folds (default 5).")
    parser.add_argument("--rf-trees", type=int, default=100, help="Random Forest trees (default 100).")
    args = parser.parse_args()
    if args.folds < 3:
        raise ValueError("Use at least 3 folds.")

    print(f"Final feature groups: {', '.join(FINAL_FEATURE_GROUPS)} "
          f"({len(FINAL_NUMERIC) + len(FINAL_CATEGORICAL)} input columns)")
    for city in resolve_cities(args.city):
        run_city(city, args)
    tables = combine_results()
    make_figures(tables)
    print("\nFINAL RESULTS ON UNSEEN TEST HOSTS (MAE in each city's own currency)")
    print(tables["selection"].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print(f"\nModels: {MODEL_DIR}\nReports: {REPORT_DIR}\nFigures: {FIGURE_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
