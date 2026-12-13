"""Tests for the inference prototype (src/predict.py): validation and prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import common
from predict import predict_listings, validate_listings


@pytest.fixture
def trained(listings):
    """A small model plus metadata in the same format script 12 saves."""
    numeric, categorical = common.FINAL_NUMERIC, common.FINAL_CATEGORICAL
    train = listings.iloc[:300]
    model = common.build_model("hist_gradient_boosting", numeric, categorical, max_iter=50)
    model.fit(train[numeric + categorical], train["price"])
    metadata = {
        "city": "Testville", "currency": "TST",
        "numeric_features": numeric, "categorical_features": categorical,
        "input_profile": common.build_input_profile(train, numeric, categorical),
    }
    # Ten listings whose values all lie inside the training ranges, so each starts out valid.
    new = train.iloc[:10][["listing_id"] + numeric + categorical].reset_index(drop=True)
    new["listing_id"] += 10_000
    return model, metadata, new


def statuses(result: pd.DataFrame) -> list[str]:
    return result["status"].tolist()


def test_valid_listings_get_positive_predictions(trained):
    model, metadata, new = trained
    result = predict_listings(new, model, metadata)
    assert statuses(result) == ["ok"] * len(new)
    assert (result["predicted_price"] > 0).all()
    assert result["listing_id"].tolist() == new["listing_id"].tolist()
    assert (result["currency"] == "TST").all()


def test_missing_column_stops_the_whole_file(trained):
    model, metadata, new = trained
    with pytest.raises(ValueError, match="room_type"):
        validate_listings(new.drop(columns="room_type"), metadata)


@pytest.mark.parametrize("column, value", [
    ("accommodates", 0),               # fewer than one guest
    ("bedrooms", -1),                  # negative count
    ("minimum_nights", 0),             # below one night
    ("has_wifi", 2),                   # flags are 0 or 1
    ("accommodates", "two"),           # not a number
    ("room_type", "Castle"),           # room type never seen
    ("instant_bookable", "yes"),       # yes/no fields use t/f
    ("latitude", 50.0),                # far outside the city
    ("room_type", None),               # required value missing
])
def test_invalid_values_are_rejected_without_a_prediction(trained, column, value):
    model, metadata, new = trained
    new = new.astype({column: object})
    new.loc[0, column] = value
    result = predict_listings(new, model, metadata)
    assert result.loc[0, "status"] == "rejected"
    assert column in result.loc[0, "messages"]
    assert np.isnan(result.loc[0, "predicted_price"])
    assert (result.loc[1:, "status"] == "ok").all(), "other rows must be unaffected"


def test_rates_must_be_between_zero_and_one(trained):
    model, metadata, new = trained
    if "host_response_rate" not in metadata["numeric_features"]:
        pytest.skip("host features are not in the final feature set")
    new.loc[0, "host_response_rate"] = 1.5
    assert validate_listings(new, metadata).loc[0, "status"] == "rejected"


def test_amenity_count_must_cover_the_amenity_flags(trained):
    model, metadata, new = trained
    new.loc[0, list(common.AMENITY_FEATURES)] = 1
    new.loc[0, "amenity_count"] = 3
    checked = validate_listings(new, metadata)
    assert checked.loc[0, "status"] == "rejected"
    assert "amenity_count" in checked.loc[0, "messages"]


def test_unseen_neighbourhood_is_predicted_with_a_warning(trained):
    model, metadata, new = trained
    new.loc[0, "neighbourhood"] = "Brand New District"
    result = predict_listings(new, model, metadata)
    assert result.loc[0, "status"] == "warning"
    assert result.loc[0, "predicted_price"] > 0


def test_values_beyond_the_training_range_get_a_warning(trained):
    model, metadata, new = trained
    new.loc[0, "accommodates"] = metadata["input_profile"]["numeric"]["accommodates"]["max"] + 5
    result = predict_listings(new, model, metadata)
    assert result.loc[0, "status"] == "warning"
    assert "training range" in result.loc[0, "messages"]


def test_missing_values_allowed_in_training_are_accepted(trained):
    model, metadata, new = trained
    new.loc[0, "bedrooms"] = np.nan          # bedrooms had gaps in training
    assert predict_listings(new, model, metadata).loc[0, "status"] == "ok"
