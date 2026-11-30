"""Rule-based "reality check": price verdict, red flags and an overall score.

All thresholds are simple, explainable rules of thumb - tweak them freely.
These checks use only the details the buyer enters. They cannot verify the car's
real accident / service / legal history.
"""
from __future__ import annotations

from dataclasses import dataclass

from .utils import inr

PENALTY = {"high": 25, "medium": 12, "low": 5, "ok": 0}

CHECKLIST = [
    "Match the chassis and engine number on the RC with the car itself.",
    "Check RC for hypothecation (loan) - make sure it is cleared and noted in writing.",
    "Verify insurance validity and the No-Claim Bonus history.",
    "Ask for the full service history and compare odometer readings across invoices.",
    "Check pending challans and the owner's name against the RC.",
    "Get an independent mechanic inspection (engine, suspension, accident repair signs, flood damage).",
    "Take a long test drive: cold start, AC, clutch / gearbox, brakes, unusual noises.",
    "Never pay a large advance before verifying documents in person.",
]


@dataclass
class Flag:
    level: str  # "high" | "medium" | "low" | "ok"
    title: str
    detail: str


def price_verdict(asking: float, low: float, mid: float, high: float) -> dict:
    """Compare the asking price with the model's fair range."""
    diff_pct = (asking - mid) / mid * 100
    if asking < low:
        return {
            "label": "Below market",
            "level": "success",
            "diff_pct": diff_pct,
            "penalty": 0,
            "text": f"Asking price is {abs(diff_pct):.0f}% below our estimate. Good news - but verify WHY it is cheap.",
        }
    if asking <= high:
        return {
            "label": "Fair price",
            "level": "success",
            "diff_pct": diff_pct,
            "penalty": 0,
            "text": "Asking price is inside the fair range for similar cars.",
        }
    if asking <= high * 1.15:
        return {
            "label": "Slightly overpriced",
            "level": "warning",
            "diff_pct": diff_pct,
            "penalty": 8,
            "text": f"Asking price is {diff_pct:.0f}% above our estimate. There is room to negotiate.",
        }
    return {
        "label": "Overpriced",
        "level": "error",
        "diff_pct": diff_pct,
        "penalty": 20,
        "text": f"Asking price is {diff_pct:.0f}% above our estimate. Negotiate hard or look at other listings.",
    }


def check_flags(
    age: int,
    km_driven: float,
    owner_num: int,
    asking: float,
    low: float,
    fuel: str,
) -> list[Flag]:
    flags: list[Flag] = []
    kpy = km_driven / max(age, 1)

    if age >= 3 and kpy < 2500:
        flags.append(Flag("high", "Suspiciously low mileage",
                          f"Only {kpy:,.0f} km/year. Genuine low-use cars exist, but this can signal odometer "
                          "tampering. Ask for service records and check pedal / seat / steering wear."))
    elif age >= 3 and kpy < 4000:
        flags.append(Flag("medium", "Unusually low mileage",
                          f"{kpy:,.0f} km/year is well below the typical 10-15k. Cross-check with service invoices."))
    if age >= 1 and kpy > 25000:
        flags.append(Flag("medium", "Very high usage",
                          f"{kpy:,.0f} km/year - possibly used as a taxi / fleet car. Check RC usage type "
                          "and inspect clutch, suspension and engine health."))
    if km_driven > 150_000:
        flags.append(Flag("medium", "High total mileage",
                          f"{km_driven:,.0f} km driven. Expect higher wear on engine, gearbox and suspension."))
    if owner_num >= 3:
        flags.append(Flag("medium", "Many previous owners",
                          "3+ owners often means the car was passed on due to recurring problems. Ask why each owner sold it."))
    elif owner_num == 2:
        flags.append(Flag("low", "Second-hand twice", "Ask the seller why the first owner sold it."))
    if low > 0 and asking < 0.7 * low:
        flags.append(Flag("high", "Too good to be true?",
                          f"Asking price ({inr(asking)}) is far below the fair range. Very cheap listings can hide "
                          "accident / flood damage, loans on the car or missing papers. Verify everything in person."))
    if fuel == "Diesel" and age >= 8:
        flags.append(Flag("medium", "Older diesel car",
                          "Some cities (e.g. Delhi NCR) have had age-based limits on older diesel / petrol vehicles, "
                          "and rules keep changing. Check current norms for your city before buying."))
    if age >= 15:
        flags.append(Flag("low", "Very old vehicle",
                          "Spare parts, safety features and resale value may be limited."))

    if not flags:
        flags.append(Flag("ok", "No major red flags", "Nothing unusual in the details you entered."))
    return flags


def reality_score(flags: list[Flag], price_penalty: int = 0) -> tuple[int, str]:
    """0-100 score (higher = safer) and a short label."""
    score = max(0, 100 - sum(PENALTY[f.level] for f in flags) - price_penalty)
    if score >= 80:
        return score, "Looks reasonable"
    if score >= 60:
        return score, "Proceed with caution"
    return score, "High risk"
