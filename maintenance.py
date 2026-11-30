"""Future maintenance-cost estimator.

IMPORTANT: there is no public dataset for this, so costs come from a transparent
rule-based table (illustrative figures in INR). Edit the dictionaries below to match
real workshop quotes. The UI labels these numbers clearly as estimates.
"""
from __future__ import annotations

import pandas as pd

TIERS = ["Budget", "Mid-range", "Premium", "Luxury"]
# annual routine service + minor repairs for a car aged 0-3 years
BASE_ANNUAL = {"Budget": 7_000, "Mid-range": 11_000, "Premium": 18_000, "Luxury": 42_000}
# big-ticket items (one-off costs)
TYRES = {"Budget": 16_000, "Mid-range": 26_000, "Premium": 50_000, "Luxury": 110_000}  # every ~45,000 km
BATTERY = {"Budget": 5_000, "Mid-range": 7_000, "Premium": 10_000, "Luxury": 28_000}  # every ~4 years
CLUTCH = {"Budget": 6_000, "Mid-range": 10_000, "Premium": 20_000, "Luxury": 45_000}  # manual, ~80,000 km
AT_SERVICE = {"Budget": 5_000, "Mid-range": 7_000, "Premium": 12_000, "Luxury": 25_000}  # automatic, ~60,000 km
MAJOR = {"Budget": 8_000, "Mid-range": 14_000, "Premium": 28_000, "Luxury": 70_000}  # ~100,000 km

FUEL_MULT = {"Petrol": 1.0, "Diesel": 1.2, "CNG": 1.15, "LPG": 1.1, "Electric": 0.6}
AUTOMATIC_MULT = 1.15


def tier_for(fair_price: float) -> str:
    """Rough segment from the car's fair market price."""
    if fair_price < 300_000:
        return "Budget"
    if fair_price < 800_000:
        return "Mid-range"
    if fair_price < 2_000_000:
        return "Premium"
    return "Luxury"


def _age_mult(age: int) -> float:
    if age <= 3:
        return 1.0
    if age <= 6:
        return 1.35
    if age <= 9:
        return 1.8
    return 2.4


def _crossed(start: float, end: float, step: float) -> bool:
    return end // step > start // step


def estimate_maintenance(
    fair_price: float,
    age: int,
    km_driven: float,
    fuel: str,
    transmission: str,
    annual_km: float = 12_000,
    years: int = 3,
) -> pd.DataFrame:
    """Year-by-year estimate for the next `years` years of ownership."""
    tier = tier_for(fair_price)
    km_mult = 1 + max(0.0, annual_km - 12_000) / 12_000 * 0.5
    rows = []
    km = float(km_driven)
    for i in range(1, years + 1):
        start_age, end_age = age + i - 1, age + i
        end_km = km + annual_km

        routine = (
            BASE_ANNUAL[tier]
            * _age_mult(start_age)
            * km_mult
            * FUEL_MULT.get(fuel, 1.0)
            * (AUTOMATIC_MULT if transmission == "Automatic" else 1.0)
        )

        big, events = 0, []
        if _crossed(km, end_km, 45_000):
            big += TYRES[tier]
            events.append("new tyres")
        if fuel != "Electric" and _crossed(start_age, end_age, 4):
            big += BATTERY[tier]
            events.append("battery")
        if transmission == "Manual" and fuel != "Electric" and _crossed(km, end_km, 80_000):
            big += CLUTCH[tier]
            events.append("clutch set")
        if transmission == "Automatic" and fuel != "Electric" and _crossed(km, end_km, 60_000):
            big += AT_SERVICE[tier]
            events.append("gearbox fluid service")
        if fuel != "Electric" and _crossed(km, end_km, 100_000):
            big += MAJOR[tier]
            events.append("major service (belts / fluids / suspension)")

        rows.append(
            {
                "Year": f"Year {i}",
                "Routine": round(routine, -2),
                "Big-ticket": big,
                "Total": round(routine, -2) + big,
                "What to expect": ", ".join(events) if events else "routine servicing only",
            }
        )
        km = end_km
    return pd.DataFrame(rows)
