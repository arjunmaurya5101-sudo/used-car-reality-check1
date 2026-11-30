"""Small helpers shared across the app."""


def inr(amount: float) -> str:
    """Format a rupee amount the way Indians read it: ₹4.35 L, ₹1.20 Cr, ₹8,500."""
    sign = "-" if amount < 0 else ""
    x = abs(float(amount))
    if x >= 1e7:
        return f"{sign}₹{x / 1e7:.2f} Cr"
    if x >= 1e5:
        return f"{sign}₹{x / 1e5:.2f} L"
    return f"{sign}₹{x:,.0f}"
