# Pitch outline (5-6 slides, 3 min demo)

1. **Problem** - First-time used-car buyers cannot tell if a price is fair, what could be hiding behind it, or what the car will cost them next year.
2. **Solution** - Used-Car Reality Check: fair-price range + deal verdict + red flags + 3-year upkeep estimate in one screen.
3. **Live demo** - Enter a real listing (e.g. 2017 Hyundai Creta Diesel, 85,000 km, 2nd owner, Rs 8.5 L) -> show verdict, flags, upkeep chart, "what moves the price".
4. **How it works** - Gradient-boosting price model (median + 10/90th percentile with calibrated range), explainable rule-based red flags, transparent maintenance table. Hold-out metrics shown inside the app.
5. **Impact** - Fewer overpaid deals, safer first purchases, a verification checklist before any advance is paid.
6. **Limitations & next steps** - Cannot verify real history (plan: RC / service-record integration), maintenance table to be replaced by workshop data, city-wise pricing, car comparison, regional-language UI.

## Demo script
1. Pick a fairly priced car -> green verdict.
2. Raise the asking price 25% -> verdict flips to "Overpriced", score drops.
3. Drop km to 9,000 on an 8-year-old car -> "Suspiciously low mileage" flag appears.
4. Open "How good is the price model?" -> show error %, R^2 and range coverage on unseen cars.
