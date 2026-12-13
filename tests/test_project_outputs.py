"""Integration checks on the real project files.

Each test is skipped when the file it needs has not been created yet, so the unit
tests can run on a fresh clone without the large data files.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import common

CITY_FILES = {city: common.MODEL_READY_DIR / f"{common.city_slug(city)}_model_features.csv"
              for city in common.CITIES}
MODEL_FILES = {city: common.MODEL_DIR / f"{common.city_slug(city)}_price_model.joblib"
               for city in common.CITIES}


@pytest.mark.parametrize("city", common.CITIES)
def test_model_ready_file_is_valid(city):
    if not CITY_FILES[city].exists():
        pytest.skip("run scripts 01-05 first")
    data = common.load_city_features(city)        # checks prices, IDs and host IDs
    assert (data["city"] == city).all()
    assert (data["currency"] == common.CITY_CURRENCY[city]).all()


@pytest.mark.parametrize("city", common.CITIES)
def test_saved_model_loads_predicts_and_beats_the_baseline(city):
    if not MODEL_FILES[city].exists() or not CITY_FILES[city].exists():
        pytest.skip("run script 12 first")
    from predict import load_city_model, predict_listings

    model, metadata = load_city_model(city)
    assert metadata["numeric_features"] == common.FINAL_NUMERIC
    assert metadata["categorical_features"] == common.FINAL_CATEGORICAL
    assert metadata["test_mae"] < metadata["baseline_test_mae"]

    columns = common.FINAL_NUMERIC + common.FINAL_CATEGORICAL
    sample = common.load_city_features(city).sample(25, random_state=0)
    result = predict_listings(sample[["listing_id"] + columns], model, metadata)
    assert (result["status"] != "rejected").all(), result["messages"].tolist()
    assert np.isfinite(result["predicted_price"]).all() and (result["predicted_price"] > 0).all()


def test_no_report_exports_host_identifiers():
    """The brief asks us not to expose host information unnecessarily."""
    new_reports = sorted(common.REPORT_DIR.glob("final_model*.csv"))
    new_reports += sorted((common.REPORT_DIR / "final_models").glob("*.csv"))
    new_reports += sorted(common.REPORT_DIR.glob("error_analysis*.csv"))
    new_reports += sorted(common.REPORT_DIR.glob("feature_importance*.csv"))
    if not new_reports:
        pytest.skip("run scripts 12-14 first")
    for path in new_reports:
        header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert "host_id" not in header, path.name


def test_metadata_records_currency_and_feature_groups():
    paths = sorted(common.MODEL_DIR.glob("*_price_model.json"))
    if not paths:
        pytest.skip("run script 12 first")
    for path in paths:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        assert metadata["currency"] == common.CITY_CURRENCY[metadata["city"]]
        assert metadata["feature_groups"] == common.FINAL_FEATURE_GROUPS
