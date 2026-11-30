"""Synthetic used-car data generator.

ONLY for demo / testing when no real dataset is present in data/cars.csv.
The prices follow simple, plausible depreciation rules - they are NOT real market data.
Replace with a real dataset (see README) before presenting results.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

# brand -> model -> (approx. new price in lakh, available fuels)
CATALOG = {
    "Maruti": {
        "Alto": (4.0, ["Petrol", "CNG"]),
        "Swift": (7.0, ["Petrol", "Diesel", "CNG"]),
        "Baleno": (8.5, ["Petrol", "CNG"]),
        "Dzire": (8.0, ["Petrol", "Diesel", "CNG"]),
        "Ertiga": (11.0, ["Petrol", "Diesel", "CNG"]),
        "Brezza": (10.5, ["Petrol", "Diesel"]),
    },
    "Hyundai": {
        "i10": (6.0, ["Petrol", "CNG"]),
        "i20": (8.5, ["Petrol", "Diesel"]),
        "Verna": (12.0, ["Petrol", "Diesel"]),
        "Creta": (15.0, ["Petrol", "Diesel"]),
        "Venue": (10.0, ["Petrol", "Diesel"]),
    },
    "Honda": {
        "Amaze": (8.0, ["Petrol", "Diesel"]),
        "City": (14.0, ["Petrol", "Diesel"]),
        "Jazz": (8.5, ["Petrol"]),
    },
    "Tata": {
        "Tiago": (6.5, ["Petrol", "CNG"]),
        "Nexon": (11.0, ["Petrol", "Diesel"]),
        "Harrier": (19.0, ["Diesel"]),
    },
    "Mahindra": {
        "Bolero": (10.0, ["Diesel"]),
        "Scorpio": (15.0, ["Diesel"]),
        "Thar": (15.0, ["Petrol", "Diesel"]),
    },
    "Toyota": {
        "Etios": (7.5, ["Petrol", "Diesel"]),
        "Innova": (20.0, ["Petrol", "Diesel"]),
        "Fortuner": (38.0, ["Petrol", "Diesel"]),
    },
    "Ford": {"Figo": (6.0, ["Petrol", "Diesel"]), "EcoSport": (10.0, ["Petrol", "Diesel"])},
    "Renault": {"Kwid": (4.5, ["Petrol"]), "Duster": (11.0, ["Petrol", "Diesel"])},
    "Volkswagen": {"Polo": (8.5, ["Petrol", "Diesel"]), "Vento": (11.0, ["Petrol", "Diesel"])},
    "Kia": {"Seltos": (14.0, ["Petrol", "Diesel"]), "Sonet": (10.0, ["Petrol", "Diesel"])},
    "BMW": {"X1": (45.0, ["Petrol", "Diesel"])},
    "Audi": {"A4": (48.0, ["Petrol", "Diesel"])},
}

VARIANTS = ["Base", "Mid", "Top"]
OWNER_LABELS = {1: "First Owner", 2: "Second Owner", 3: "Third Owner", 4: "Fourth & Above Owner"}


def _depreciation(age: int) -> float:
    return 0.95 if age == 0 else 0.82 * 0.915 ** (age - 1)


def generate(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame with the same raw columns as the CarDekho datasets."""
    rng = np.random.default_rng(seed)
    this_year = date.today().year
    models = [(b, m, v) for b, ms in CATALOG.items() for m, v in ms.items()]
    rows = []
    for _ in range(n):
        brand, model, (new_lakh, fuels) = models[rng.integers(len(models))]
        year = int(rng.integers(this_year - 15, this_year + 1))
        age = this_year - year
        fuel = str(rng.choice(fuels))
        transmission = "Automatic" if rng.random() < 0.25 else "Manual"
        owner = int(rng.choice([1, 2, 3, 4], p=[0.62, 0.27, 0.08, 0.03]))
        seller = "Dealer" if rng.random() < 0.3 else "Individual"
        per_year = float(np.clip(rng.normal(12000, 4500), 3000, 30000))
        km = int(max(1000, per_year * max(age, 0.5)))

        price = new_lakh * 1e5 * _depreciation(age)
        price *= float(np.clip(1 - 0.02 * ((km - 12000 * max(age, 1)) / 10000), 0.6, 1.12))
        price *= {"Diesel": 1.06 if age < 8 else 0.92, "CNG": 0.93}.get(fuel, 1.0)
        price *= 1.08 if transmission == "Automatic" else 1.0
        price *= {1: 1.0, 2: 0.93, 3: 0.86, 4: 0.78}[owner]
        price *= 1.05 if seller == "Dealer" else 1.0
        price *= float(rng.lognormal(0, 0.08))

        rows.append(
            {
                "name": f"{brand} {model} {rng.choice(VARIANTS)}",
                "year": year,
                "selling_price": int(round(price, -3)),
                "km_driven": km,
                "fuel": fuel,
                "seller_type": seller,
                "transmission": transmission,
                "owner": OWNER_LABELS[owner],
            }
        )
    return pd.DataFrame(rows)
