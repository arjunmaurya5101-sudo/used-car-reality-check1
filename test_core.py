import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src import data as D
from src import maintenance as MT
from src import model as M
from src import red_flags as R
from src.synthetic import generate


@pytest.fixture(scope="module")
def bundle():
    df = D.clean(generate(n=1500))
    return M.train(df, "synthetic", D.CURRENT_YEAR)


def _row(year, km=60000, owner=1, brand="Maruti", model="Swift", fuel="Petrol"):
    return D.build_input_row(brand, model, year, km, fuel, "Manual", "Individual", owner)


def test_split_name():
    assert D.split_name("Maruti Swift Dzire VDI") == ("Maruti", "Swift")
    assert D.split_name("Land Rover Discovery Sport")[0] == "Land Rover"


def test_price_range_is_ordered(bundle):
    p = M.predict_price(bundle, _row(D.CURRENT_YEAR - 5))
    assert 0 < p["low"] <= p["mid"] <= p["high"]


def test_newer_and_lower_km_costs_more(bundle):
    new = M.predict_price(bundle, _row(D.CURRENT_YEAR - 2, km=25000))["mid"]
    old = M.predict_price(bundle, _row(D.CURRENT_YEAR - 10, km=120000))["mid"]
    assert new > old


def test_unknown_model_does_not_crash(bundle):
    p = M.predict_price(bundle, _row(D.CURRENT_YEAR - 4, model="TotallyNewModel"))
    assert p["mid"] > 0


def test_verdicts():
    assert R.price_verdict(400_000, 380_000, 420_000, 460_000)["label"] == "Fair price"
    assert R.price_verdict(300_000, 380_000, 420_000, 460_000)["label"] == "Below market"
    assert R.price_verdict(500_000, 380_000, 420_000, 460_000)["label"] == "Slightly overpriced"
    assert R.price_verdict(700_000, 380_000, 420_000, 460_000)["label"] == "Overpriced"


def test_low_mileage_and_cheap_flags():
    flags = R.check_flags(age=8, km_driven=9000, owner_num=3, asking=200_000, low=400_000, fuel="Petrol")
    titles = {f.title for f in flags}
    assert "Suspiciously low mileage" in titles
    assert "Too good to be true?" in titles
    assert "Many previous owners" in titles
    score, _ = R.reality_score(flags)
    assert score < 60


def test_clean_car_has_ok_flag():
    flags = R.check_flags(age=4, km_driven=48000, owner_num=1, asking=400_000, low=380_000, fuel="Petrol")
    assert [f.level for f in flags] == ["ok"]


def test_maintenance_older_car_costs_more():
    young = MT.estimate_maintenance(500_000, age=2, km_driven=20_000, fuel="Petrol", transmission="Manual")
    old = MT.estimate_maintenance(500_000, age=9, km_driven=110_000, fuel="Petrol", transmission="Manual")
    assert old["Total"].sum() > young["Total"].sum()
    assert len(young) == 3


def test_what_moves_price(bundle):
    params = dict(brand="Hyundai", model="Creta", year=D.CURRENT_YEAR - 5, km_driven=60000, fuel="Diesel",
                  transmission="Manual", seller_type="Individual", owner_num=2)
    deltas = dict(M.what_moves_price(bundle, params))
    assert deltas["20,000 km less driven"] >= 0
    assert deltas["1 year newer"] > 0
