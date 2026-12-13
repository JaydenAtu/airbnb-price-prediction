"""Shared test setup: make src/ importable and provide a small synthetic city.

Run all tests from the Project_1 folder with:  python -m pytest tests -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import common  # noqa: E402  (needs the path above)


def make_listings(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """A small fake city with every feature column, realistic gaps and a few oddities.

    Price rises with guests, entire places and pools, so a working model must beat
    the median baseline on it.
    """
    rng = np.random.default_rng(seed)
    room = rng.choice(["Entire place", "Private room", "Shared room"], n, p=[0.6, 0.3, 0.1])
    accommodates = rng.integers(1, 9, n)
    has_pool = rng.integers(0, 2, n)
    flags = {name: rng.integers(0, 2, n) for name in common.AMENITY_FEATURES}
    flags["has_pool"] = has_pool
    flag_total = np.sum(list(flags.values()), axis=0)
    price = (300 * accommodates * np.where(room == "Entire place", 2.0, 1.0)
             * np.where(has_pool == 1, 1.5, 1.0) * rng.lognormal(0, 0.2, n)).round()

    data = pd.DataFrame({
        "listing_id": np.arange(1, n + 1),
        "host_id": rng.integers(1, n // 3, n),            # many hosts own several listings
        "city": "Testville", "currency": "TST", "price": price,
        "neighbourhood": rng.choice(["North", "South", "East", "West"], n),
        "property_type": rng.choice(["Entire apartment", "Private room in house", "Villa"], n),
        "room_type": room,
        "instant_bookable": rng.choice(["t", "f"], n),
        "latitude": rng.uniform(13.6, 13.9, n),
        "longitude": rng.uniform(100.4, 100.8, n),
        "accommodates": accommodates,
        "bedrooms": np.where(rng.random(n) < 0.1, np.nan, np.ceil(accommodates / 2)),
        "minimum_nights": rng.integers(1, 30, n),
        "maximum_nights": np.where(rng.random(n) < 0.02, 2_147_483_647, 1125),
        "amenity_count": flag_total + rng.integers(0, 20, n),
        **flags,
        "host_response_time": rng.choice(["within an hour", "within a day", None], n),
        "host_is_superhost": rng.choice(["t", "f"], n),
        "host_has_profile_pic": rng.choice(["t", "f"], n, p=[0.95, 0.05]),
        "host_identity_verified": rng.choice(["t", "f"], n),
        "host_response_rate": np.where(rng.random(n) < 0.3, np.nan, rng.uniform(0.5, 1, n)),
        "host_acceptance_rate": np.where(rng.random(n) < 0.3, np.nan, rng.uniform(0.3, 1, n)),
        "host_total_listings_count": rng.integers(1, 50, n).astype(float),
    })
    for column in common.FEATURE_GROUPS["reviews"]:
        top = 100 if column == "review_scores_rating" else 10
        data[column] = np.where(rng.random(n) < 0.4, np.nan, rng.uniform(top * 0.6, top, n))
    return data


@pytest.fixture
def listings() -> pd.DataFrame:
    return make_listings()
