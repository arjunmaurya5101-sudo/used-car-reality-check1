"""Fair-price model.

Three gradient-boosting models are trained on log(price):
    * median  -> point estimate
    * 10th / 90th percentile (quantile loss) -> an 80% fair-price range
"""
from __future__ import annotations

from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import data as D

MODEL_PATH = D.ROOT / "models" / "price_model.joblib"
LOW_Q, HIGH_Q = 0.10, 0.90
# Datasets are often a few years old; nudge prices up for the gap. Editable assumption.
INFLATION_PER_YEAR = 0.04


def _pipeline(**reg_kwargs) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False),
                D.CATEGORICAL,
            ),
            ("num", "passthrough", D.NUMERIC),
        ]
    )
    reg = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.07, max_leaf_nodes=24, l2_regularization=1.0, random_state=42, **reg_kwargs
    )
    return Pipeline([("pre", pre), ("reg", reg)])


def train(df_raw: pd.DataFrame, source: str, snapshot_year: int | None = None) -> dict:
    """Train all models, evaluate on a hold-out set, refit on everything, return a bundle."""
    snapshot_year = int(snapshot_year or df_raw["year"].max())
    df = D.prepare(df_raw, snapshot_year)
    X, y = df[D.FEATURES], np.log1p(df["selling_price"])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    mid = _pipeline(loss="squared_error").fit(X_tr, y_tr)
    low = _pipeline(loss="quantile", quantile=LOW_Q).fit(X_tr, y_tr)
    high = _pipeline(loss="quantile", quantile=HIGH_Q).fit(X_tr, y_tr)

    true = np.expm1(y_te.to_numpy())
    pred = np.expm1(mid.predict(X_te))
    lo, hi = np.expm1(low.predict(X_te)), np.expm1(high.predict(X_te))
    # Calibrate the range: raw quantile models are usually a bit too narrow. Pick a widening
    # factor on one half of the hold-out set and report coverage on the other half.
    d_lo, d_hi = np.clip(pred - lo, 1e-9, None), np.clip(hi - pred, 1e-9, None)
    half = len(true) // 2
    range_scale = 1.0
    for k in np.arange(1.0, 3.01, 0.05):
        range_scale = float(k)
        inside = (true[:half] >= pred[:half] - k * d_lo[:half]) & (true[:half] <= pred[:half] + k * d_hi[:half])
        if inside.mean() >= (HIGH_Q - LOW_Q):
            break
    k = range_scale
    covered = (true[half:] >= pred[half:] - k * d_lo[half:]) & (true[half:] <= pred[half:] + k * d_hi[half:])
    metrics = {
        "rows": int(len(df)),
        "mae_inr": float(mean_absolute_error(true, pred)),
        "median_error_pct": float(np.median(np.abs(pred - true) / true) * 100),
        "r2": float(r2_score(true, pred)),
        "range_coverage_pct": float(covered.mean() * 100),
    }

    imp = permutation_importance(
        mid, X_te, y_te, n_repeats=3, random_state=42, scoring="neg_mean_absolute_error"
    )
    raw_imp = pd.Series(np.clip(imp.importances_mean, 0, None), index=X_te.columns)
    importance = (raw_imp / max(raw_imp.sum(), 1e-9) * 100).sort_values(ascending=False).round(1).to_dict()

    # final models use all data
    mid, low, high = (
        _pipeline(loss="squared_error").fit(X, y),
        _pipeline(loss="quantile", quantile=LOW_Q).fit(X, y),
        _pipeline(loss="quantile", quantile=HIGH_Q).fit(X, y),
    )

    catalog = {b: sorted(g["model"].unique()) for b, g in df.groupby("brand")}
    options = {
        "catalog": catalog,
        "fuel": df["fuel"].value_counts().index.tolist(),
        "transmission": df["transmission"].value_counts().index.tolist(),
        "seller_type": df["seller_type"].value_counts().index.tolist(),
    }
    return {
        "mid": mid,
        "low": low,
        "high": high,
        "snapshot_year": snapshot_year,
        "range_scale": range_scale,
        "source": source,
        "metrics": metrics,
        "importance": importance,
        "options": options,
    }


def save(bundle: dict, path=MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_or_train(force: bool = False) -> dict:
    """Load the saved model; train (and save) one if it's missing or unreadable."""
    if MODEL_PATH.exists() and not force:
        try:
            return joblib.load(MODEL_PATH)
        except Exception:  # e.g. scikit-learn version mismatch -> just retrain
            pass
    df, source = D.load_training_data()
    snapshot = D.CURRENT_YEAR if source == "synthetic" else None
    bundle = train(df, source, snapshot)
    save(bundle)
    return bundle


def _round(x: float, step: int = 1000) -> int:
    return int(round(x / step) * step)


def predict_price(bundle: dict, row: pd.DataFrame, current_year: int | None = None) -> dict:
    """Return {'low','mid','high'} fair price in INR for a one-row input."""
    cy = current_year or date.today().year
    adj = (1 + INFLATION_PER_YEAR) ** max(0, cy - bundle["snapshot_year"])
    mid = float(np.expm1(bundle["mid"].predict(row)[0]))
    lo = float(np.expm1(bundle["low"].predict(row)[0]))
    hi = float(np.expm1(bundle["high"].predict(row)[0]))
    k = bundle.get("range_scale", 1.0)
    lo = mid - k * max(mid - lo, 0.0)  # widen using the calibrated factor; also guards quantile crossing
    hi = mid + k * max(hi - mid, 0.0)
    mid, lo, hi = mid * adj, max(lo, 0.0) * adj, hi * adj
    return {"low": _round(lo), "mid": _round(mid), "high": _round(hi)}


def what_moves_price(bundle: dict, params: dict, current_year: int | None = None) -> list[tuple[str, int]]:
    """Counterfactuals: how much would the fair price change if one thing were different?"""
    cy = current_year or date.today().year
    base = predict_price(bundle, D.build_input_row(**params, current_year=cy), cy)["mid"]
    scenarios: list[tuple[str, dict]] = []
    if params["km_driven"] >= 20000:
        scenarios.append(("20,000 km less driven", {"km_driven": params["km_driven"] - 20000}))
    scenarios.append(("20,000 km more driven", {"km_driven": params["km_driven"] + 20000}))
    if params["year"] < cy:
        scenarios.append(("1 year newer", {"year": params["year"] + 1}))
    scenarios.append(("1 year older", {"year": params["year"] - 1}))
    if params["owner_num"] > 1:
        scenarios.append(("One fewer previous owner", {"owner_num": params["owner_num"] - 1}))
    scenarios.append(("One more previous owner", {"owner_num": min(params["owner_num"] + 1, 4)}))

    out = []
    for label, change in scenarios:
        new = predict_price(bundle, D.build_input_row(**{**params, **change}, current_year=cy), cy)["mid"]
        out.append((label, int(new - base)))
    return out
