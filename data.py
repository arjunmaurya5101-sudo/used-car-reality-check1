"""Data loading, cleaning and feature engineering.

Expected CSV columns (CarDekho-style, extra columns are ignored):
    name, year, selling_price, km_driven, fuel, seller_type, transmission, owner
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cars.csv"
CURRENT_YEAR = date.today().year

REQUIRED = ["name", "year", "selling_price", "km_driven", "fuel", "seller_type", "transmission", "owner"]
CATEGORICAL = ["brand", "model", "fuel", "transmission", "seller_type"]
NUMERIC = ["car_age", "km_driven", "km_per_year", "owner_num"]
FEATURES = CATEGORICAL + NUMERIC

OWNER_MAP = {
    "first owner": 1,
    "second owner": 2,
    "third owner": 3,
    "fourth & above owner": 4,
    "test drive car": 0,
}
OWNER_LABELS = {1: "First Owner", 2: "Second Owner", 3: "Third Owner", 4: "Fourth & Above Owner"}
FUEL_MAP = {"petrol": "Petrol", "diesel": "Diesel", "cng": "CNG", "lpg": "LPG", "electric": "Electric"}
TWO_WORD_BRANDS = {"land": "Land Rover", "mercedes-benz": "Mercedes-Benz"}


def split_name(name: str) -> tuple[str, str]:
    """'Maruti Swift Dzire VDI' -> ('Maruti', 'Swift')."""
    tokens = str(name).split()
    if not tokens:
        return "Unknown", "Unknown"
    first = tokens[0].lower()
    if first in TWO_WORD_BRANDS:
        brand = TWO_WORD_BRANDS[first]
        rest = tokens[2:]
    else:
        # keep short acronyms (BMW, MG) as-is, tidy long ALL-CAPS or all-lowercase names
        t = tokens[0]
        brand = t.capitalize() if (t.isupper() and len(t) > 3) or t.islower() else t
        rest = tokens[1:]
    model = rest[0] if rest else "Unknown"
    return brand, model


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, fix types and drop obviously bad rows."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}. Found: {list(df.columns)}")

    df = df[REQUIRED].dropna().drop_duplicates()
    for col in ["year", "selling_price", "km_driven"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()

    df["fuel"] = df["fuel"].astype(str).str.strip().map(lambda s: FUEL_MAP.get(s.lower(), s.title()))
    df["transmission"] = df["transmission"].astype(str).str.strip().str.title()
    df["seller_type"] = df["seller_type"].astype(str).str.strip()
    df["owner"] = df["owner"].astype(str).str.strip()

    df = df[(df["selling_price"] > 0) & (df["km_driven"] >= 0) & (df["year"] >= 1990)]
    # trim extreme outliers (typos, exotic cars) so one row can't distort the model
    lo, hi = df["selling_price"].quantile([0.005, 0.995])
    df = df[df["selling_price"].between(lo, hi) & (df["km_driven"] < 500_000)]
    return df.reset_index(drop=True)


def prepare(df: pd.DataFrame, snapshot_year: int) -> pd.DataFrame:
    """Add model features. `snapshot_year` = year the listings were collected."""
    df = df.copy()
    names = df["name"].map(split_name)
    df["brand"] = [n[0] for n in names]
    df["model"] = [n[1] for n in names]
    df["car_age"] = (snapshot_year - df["year"]).clip(lower=0)
    df["km_per_year"] = df["km_driven"] / df["car_age"].clip(lower=1)
    df["owner_num"] = df["owner"].str.lower().map(OWNER_MAP).fillna(1).astype(int)
    return df


def load_training_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, str]:
    """Return (clean raw dataframe, source) where source is 'real' or 'synthetic'."""
    if Path(path).exists():
        return clean(pd.read_csv(path)), "real"
    from .synthetic import generate

    return clean(generate()), "synthetic"


def build_input_row(
    brand: str,
    model: str,
    year: int,
    km_driven: float,
    fuel: str,
    transmission: str,
    seller_type: str,
    owner_num: int,
    current_year: int = CURRENT_YEAR,
) -> pd.DataFrame:
    """One-row DataFrame in the exact format the model expects."""
    age = max(current_year - int(year), 0)
    return pd.DataFrame(
        [
            {
                "brand": brand,
                "model": model,
                "fuel": fuel,
                "transmission": transmission,
                "seller_type": seller_type,
                "car_age": age,
                "km_driven": float(km_driven),
                "km_per_year": float(km_driven) / max(age, 1),
                "owner_num": int(owner_num),
            }
        ]
    )[FEATURES]
