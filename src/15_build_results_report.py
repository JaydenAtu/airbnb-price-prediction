"""Collect every result into one Markdown report: outputs/reports/FINAL_RESULTS.md

The report is generated from the CSV files written by scripts 01-14, so its numbers
always match the latest run. Interpretation and methodology live in README.md; this
file is the evidence behind it. Sections whose input files are missing are skipped
with a note, so the report can be built at any stage.

Run from the Project_1 folder, after the other scripts:
    python src/15_build_results_report.py
"""
from __future__ import annotations
import json
import sys
from datetime import date
import pandas as pd
import sklearn

from common import (CITIES, FINAL_FEATURE_GROUPS, FINAL_SPLIT_SEED, MODEL_DIR, REPORT_DIR,
                    city_slug, split_columns)

OUTPUT = REPORT_DIR / "FINAL_RESULTS.md"


def table(frame: pd.DataFrame, decimals: int = 2) -> str:
    """A small Markdown table writer (avoids needing the 'tabulate' package)."""
    def cell(value) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:,.{decimals}f}"
        if isinstance(value, (int,)) and not isinstance(value, bool):
            return f"{value:,}"
        return str(value)
    columns = list(frame.columns)
    numeric = [pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
               for c in columns]
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join("---:" if n else "---" for n in numeric) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def read(name: str) -> pd.DataFrame | None:
    path = REPORT_DIR / name
    return pd.read_csv(path) if path.exists() else None


def section_data() -> list[str]:
    lines = ["## 1. Data used", ""]
    audit = REPORT_DIR / "data_audit_summary.txt"
    cleaning = REPORT_DIR / "cleaning_stage1_summary.txt"
    for path in (audit, cleaning):
        if path.exists():
            lines += ["```", path.read_text(encoding="utf-8").strip(), "```", ""]
    counts = read("model_feature_dataset_summary.csv")
    if counts is not None:
        keep = ["city", "currency", "listing_count", "unique_hosts",
                "listings_from_multi_listing_hosts_pct", "median_price_local"]
        lines += ["Listings per city after cleaning (prices in local currency):", "",
                  table(counts[keep]), ""]
    return lines


def section_split() -> list[str]:
    summary = read("bangkok_repeated_split_summary.csv")
    if summary is None:
        return ["## 2. Split strategy (script 09)", "", "_Not run yet._", ""]
    if "population" not in summary.columns:      # file written by the pre-audit version of 09
        return ["## 2. Split strategy (script 09)", "",
                "_Output is in the old format: re-run `python src/09_compare_split_strategies.py`._", ""]
    keep = summary[summary["population"] == "overall"][
        ["split_strategy", "feature_set", "runs", "mae_mean", "mae_std", "rmse_mean", "r2_mean",
         "test_listing_rows_from_seen_hosts_pct_mean"]]
    return ["## 2. Split strategy: random vs host-grouped (script 09, Bangkok)", "",
            "Overall test MAE/RMSE in THB, mean over repeated splits.", "", table(keep), ""]


def section_outliers() -> list[str]:
    summary = read("outlier_sensitivity_bangkok_summary.csv")
    if summary is None:
        return ["## 3. Outlier policy (script 10)", "", "_Not run yet._", ""]
    keep = summary[["population", "policy", "train_excluded_pct", "mae_mean", "rmse_mean",
                    "mdape_pct_mean", "mae_change_vs_full_pct", "seeds_with_lower_mae_than_full"]]
    lines = ["## 3. Outlier policy: trimming extreme prices from training (script 10, Bangkok)", "",
             "Policy kept: `full` (no listing removed). MAE in THB.", "", table(keep), ""]
    cities = read("outlier_sensitivity_all_cities_summary.csv")
    if cities is not None:
        trimmed = cities[cities["policy"].isin(["trim_p99", "trim_p995"])]
        wide = trimmed.pivot_table(index="city", columns=["population", "policy"],
                                   values="mae_change_vs_full_pct", sort=False)
        wide.columns = [f"{population} {policy}" for population, policy in wide.columns]
        order = [f"{p} {q}" for p in ["ordinary", "extreme", "overall"] for q in ["trim_p99", "trim_p995"]]
        lines += ["All cities (from `--city all`; see the file for its settings): % change in MAE "
                  "versus `full` (negative = trimming lowered MAE).", "",
                  table(wide[order].reset_index()), ""]
    return lines


def section_ablation() -> list[str]:
    lines = ["## 4. Feature ablation (script 11)", ""]
    effects = read("feature_ablation_bangkok_group_effects.csv")
    if effects is not None:
        shown = effects[effects["population"].isin(["overall", "ordinary", "reviewed"])]
        wide = shown.pivot_table(index=["design", "group"], columns="population",
                                 values="gain_pct_mean", sort=False).reset_index()
        helped = shown[shown["population"] == "overall"].set_index(["design", "group"])
        wide["overall_splits_helped"] = [
            f"{helped.loc[(d, g), 'splits_helped']}/{helped.loc[(d, g), 'splits']}"
            for d, g in zip(wide["design"], wide["group"])]
        lines += ["Bangkok, 5 host-grouped splits. `gain` = % lower MAE WITH the group "
                  "(positive = the group helps).", "", table(wide), ""]
    combined = read("feature_ablation_all_cities_group_effects.csv")
    if combined is not None:
        drop = combined[(combined["design"] == "drop_one") & (combined["population"] == "overall")]
        wide = drop.pivot(index="city", columns="group", values="gain_pct_mean")
        wide = wide[[g for g in ["property", "location", "booking", "amenities", "host", "reviews"]
                     if g in wide.columns]].reset_index()
        lines += ["All ten cities, drop-one design (3 splits, 30 trees): % MAE increase when the "
                  "group is removed from all six (overall population).", "", table(wide), ""]
    numeric, categorical = split_columns(FINAL_FEATURE_GROUPS)
    lines += [f"**Final feature groups:** {', '.join(FINAL_FEATURE_GROUPS)} "
              f"({len(numeric)} numeric + {len(categorical)} categorical inputs).", ""]
    return lines


def section_models() -> list[str]:
    selection = read("final_model_selection_by_city.csv")
    cv = read("final_model_cv_summary_all_cities.csv")
    if selection is None or cv is None:
        return ["## 5. Final models (script 12)", "", "_Not run yet._", ""]
    beats = int((selection["mae_improvement_vs_baseline_pct"] > 0).sum())
    lines = ["## 5. Final models (script 12)", "",
             f"Host-grouped hold-out (seed {FINAL_SPLIT_SEED}, 20% of hosts). Approach chosen per "
             "city by 5-fold host-grouped CV on the training hosts; test hosts used once. "
             f"The selected model beats the median baseline on test MAE in **{beats} of "
             f"{len(selection)}** cities.", "",
             "### 5.1 Results on unseen test hosts (MAE/RMSE in local currency)", "",
             table(selection), "",
             "### 5.2 Cross-validation on training hosts, with the overfitting check", "",
             "`cv_to_train_mae_ratio` = CV MAE / MAE on the rows the model was fitted on. "
             "Far above 1 = the model fits its training rows much better than unseen hosts.", ""]
    keep = ["city", "model", "cv_mae_mean", "cv_mae_std", "train_mae_mean",
            "cv_to_train_mae_ratio", "cv_mae_vs_baseline_pct", "selected"]
    lines += [table(cv[keep]), ""]
    test = read("final_model_test_results_all_cities.csv")
    if test is not None:
        order = ["median_baseline", "ridge", "random_forest", "hist_gradient_boosting"]
        wide = test[test["population"] == "overall"].pivot(index="city", columns="model",
                                                           values="mae")[order].reset_index()
        lines += ["### 5.3 Test MAE of every approach (for transparency; selection used CV only)",
                  "", table(wide), ""]
    return lines


def section_errors() -> list[str]:
    comparison = read("error_analysis_city_comparison.csv")
    if comparison is None:
        return ["## 6. Error analysis (script 13)", "", "_Not run yet._", ""]
    keep = ["city", "currency", "selected_model", "mdape_pct", "mae_pct_of_median_price",
            "within_20pct", "within_50pct", "median_pred_to_actual",
            "mae_improvement_vs_baseline_pct", "top1pct_errors_share_of_squared_error_pct"]
    comparison = comparison.rename(columns={comparison.columns[0]: "city"})
    lines = ["## 6. Error analysis on test hosts (script 13)", "",
             "Scale-free measures, so cities can be compared despite different currencies.", "",
             table(comparison[keep], 2), ""]
    deciles = read("error_analysis_by_price_decile.csv")
    if deciles is not None:
        wide = deciles.pivot(index="city", columns="price_decile",
                             values="median_pred_to_actual").reset_index()
        wide.columns = ["city"] + [f"D{c}" for c in wide.columns[1:]]
        lines += ["Median predicted/actual price by actual-price decile "
                  "(D1 = cheapest 10%; 1.00 = unbiased):", "", table(wide), ""]
    rooms = read("error_analysis_by_room_type.csv")
    if rooms is not None:
        wide = rooms.pivot(index="city", columns="room_type", values="mdape_pct").reset_index()
        lines += ["MdAPE (%) by room type (segments with at least 30 test listings):", "",
                  table(wide, 1), ""]
    return lines


def section_importance() -> list[str]:
    groups = read("feature_importance_groups_all_cities.csv")
    if groups is None:
        return ["## 7. Feature importance (script 14)", "", "_Not run yet._", ""]
    wide = groups.pivot(index="city", columns="name", values="mae_increase_pct_mean").reset_index()
    features = read("feature_importance_features_all_cities.csv")
    lines = ["## 7. What the models rely on (script 14, permutation importance on test hosts)", "",
             "% increase in test MAE when a feature group is shuffled:", "", table(wide, 1), ""]
    if features is not None:
        ranked = features.sort_values("mae_increase_pct_mean", ascending=False)
        top = pd.DataFrame([
            {"city": city, "top three individual inputs": ", ".join(
                f"{name} ({value:.0f}%)" for name, value in
                zip(part["name"].head(3), part["mae_increase_pct_mean"].head(3)))}
            for city, part in ranked.groupby("city", sort=False)])
        top = top.set_index("city").loc[[c for c in CITIES if c in set(top["city"])]].reset_index()
        lines += [table(top), ""]
    return lines


def section_models_saved() -> list[str]:
    lines = ["## 8. Saved models", "", "| city | file | model | test MAE | currency |",
             "|---|---|---|---:|---|"]
    found = False
    for city in CITIES:
        path = MODEL_DIR / f"{city_slug(city)}_price_model.json"
        if path.exists():
            found = True
            meta = json.loads(path.read_text(encoding="utf-8"))
            lines.append(f"| {city} | models/{city_slug(city)}_price_model.joblib | "
                         f"{meta['model_type']} | {meta['test_mae']:,.2f} | {meta['currency']} |")
    return (lines if found else ["## 8. Saved models", "", "_Not trained yet._"]) + [""]


def main() -> None:
    lines = ["# Airbnb price prediction: final results", "",
             f"Generated by `src/15_build_results_report.py` on {date.today().isoformat()} "
             f"(scikit-learn {sklearn.__version__}). Every number below is read from the files "
             "in `outputs/reports/`. Methodology and interpretation: see `README.md`.", ""]
    for section in (section_data, section_split, section_outliers, section_ablation,
                    section_models, section_errors, section_importance, section_models_saved):
        lines += section()
    figures = sorted(p.name for p in (REPORT_DIR.parent / "figures").glob("*.png"))
    lines += ["## 9. Figures", ""] + [f"- `outputs/figures/{name}`" for name in figures] + [""]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {OUTPUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
