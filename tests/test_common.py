"""Unit tests for the shared definitions in src/common.py (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import common


def test_feature_groups_match_the_canonical_column_lists():
    in_groups = [column for columns in common.FEATURE_GROUPS.values() for column in columns]
    assert len(in_groups) == len(set(in_groups)), "a column belongs to two groups"
    assert set(in_groups) == set(common.NUMERIC_ORDER) | set(common.CATEGORICAL_ORDER)
    assert set(common.FINAL_FEATURE_GROUPS) <= set(common.FEATURE_GROUPS)
    assert {"property", "location"} <= set(common.FINAL_FEATURE_GROUPS)


def test_identifiers_and_target_are_never_features():
    forbidden = {"listing_id", "host_id", "price", "review_scores_value", "host_since", "city"}
    assert not forbidden & set(common.ALL_FEATURES)


def test_split_columns_returns_canonical_order():
    numeric, categorical = common.split_columns(["host", "property"])
    assert numeric == ["accommodates", "bedrooms", "host_response_rate",
                       "host_acceptance_rate", "host_total_listings_count"]
    assert categorical == ["property_type", "room_type", "host_response_time",
                           "host_is_superhost", "host_has_profile_pic", "host_identity_verified"]
    with pytest.raises(ValueError):
        common.split_columns(["weather"])


def test_host_grouped_split_never_shares_a_host(listings):
    train_idx, test_idx = common.host_grouped_split(listings, test_size=0.2, seed=100)
    train_hosts = set(listings.iloc[train_idx]["host_id"])
    test_hosts = set(listings.iloc[test_idx]["host_id"])
    assert not train_hosts & test_hosts
    assert len(train_idx) + len(test_idx) == len(listings)
    again, _ = common.host_grouped_split(listings, test_size=0.2, seed=100)
    assert np.array_equal(train_idx, again), "the same seed must give the same split"


def test_error_metrics_on_known_values():
    metrics = common.error_metrics(np.array([100, 200, 400]), np.array([110, 180, 400]))
    assert metrics["mae"] == pytest.approx(10.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(500 / 3))
    assert metrics["mdape_pct"] == pytest.approx(10.0)
    assert metrics["median_pred_to_actual"] == pytest.approx(1.0)


def test_negative_predictions_are_treated_as_zero():
    metrics = common.error_metrics(np.array([100.0]), np.array([-50.0]))
    assert metrics["mae"] == pytest.approx(100.0)


def test_score_populations_splits_on_the_threshold():
    scores = common.score_populations(np.array([100, 200, 5000, 6000]),
                                      np.array([100, 200, 1000, 1000]), p99_threshold=1000)
    assert scores["overall"]["n"] == 4
    assert scores["ordinary"]["n"] == 2 and scores["ordinary"]["mae"] == 0
    assert scores["extreme"]["n"] == 2 and scores["extreme"]["mae"] == pytest.approx(4500)


@pytest.mark.parametrize("kind", ["ridge", "random_forest", "hist_gradient_boosting"])
def test_every_model_kind_fits_handles_gaps_and_beats_the_baseline(listings, kind):
    numeric, categorical = common.FINAL_NUMERIC, common.FINAL_CATEGORICAL
    train, test = listings.iloc[:300], listings.iloc[300:].copy()
    test.loc[test.index[:5], "neighbourhood"] = "Never seen before"   # unseen category
    settings = {"n_estimators": 30} if kind == "random_forest" else {}
    model = common.build_model(kind, numeric, categorical, **settings)
    model.fit(train[numeric + categorical], train["price"])

    predicted = common.predict_price(model, test[numeric + categorical])
    assert np.isfinite(predicted).all() and (predicted >= 0).all()
    model_mae = np.mean(np.abs(predicted - test["price"]))
    baseline_mae = np.mean(np.abs(np.median(train["price"]) - test["price"]))
    assert model_mae < baseline_mae


def test_unknown_model_kind_is_rejected():
    with pytest.raises(ValueError):
        common.build_model("magic", ["accommodates"], ["room_type"])


def test_resolve_cities():
    assert common.resolve_cities("all") == common.CITIES
    assert common.resolve_cities("new york") == ["New York"]
    assert common.city_slug("Rio de Janeiro") == "rio_de_janeiro"
    with pytest.raises(ValueError):
        common.resolve_cities("Atlantis")


def test_input_profile_records_ranges_and_categories(listings):
    profile = common.build_input_profile(listings, ["accommodates", "bedrooms"], ["room_type"])
    assert profile["numeric"]["accommodates"]["min"] == listings["accommodates"].min()
    assert profile["numeric"]["bedrooms"]["missing_allowed"] is True
    assert profile["numeric"]["accommodates"]["missing_allowed"] is False
    assert profile["categorical"]["room_type"]["categories"] == sorted(listings["room_type"].unique())


def test_load_city_features_rejects_bad_prices(tmp_path, monkeypatch, listings):
    bad = listings.copy()
    bad.loc[0, "price"] = 0
    bad.to_csv(tmp_path / "testville_model_features.csv", index=False)
    monkeypatch.setattr(common, "MODEL_READY_DIR", tmp_path)
    with pytest.raises(ValueError, match="positive"):
        common.load_city_features("Testville")
    listings.to_csv(tmp_path / "testville_model_features.csv", index=False)
    assert len(common.load_city_features("Testville")) == len(listings)
