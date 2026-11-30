"""Used-Car Reality Check - Streamlit app.   Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src import data as D
from src import maintenance as MT
from src import model as M
from src import red_flags as R
from src.utils import inr

st.set_page_config(page_title="Used-Car Reality Check", page_icon="🚗", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem;}
      .verdict {padding: 1rem 1.2rem; border-radius: 12px; font-size: 1.05rem; margin: .5rem 0 1rem 0;}
      .verdict.success {background:#e8f6ec; border-left:6px solid #2e9e57; color:#14532d;}
      .verdict.warning {background:#fff6e0; border-left:6px solid #e0a100; color:#6b4b00;}
      .verdict.error   {background:#fdeaea; border-left:6px solid #d33a3a; color:#7a1414;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading price model (first run trains it - takes a few seconds)...")
def get_bundle() -> dict:
    return M.load_or_train()


bundle = get_bundle()
opts = bundle["options"]
cy = D.CURRENT_YEAR

# ---------------------------------------------------------------- sidebar inputs
st.sidebar.header("🔧 Car details")
brand = st.sidebar.selectbox("Brand", sorted(opts["catalog"]))
model_name = st.sidebar.selectbox("Model", opts["catalog"][brand])
year = st.sidebar.number_input("Manufacturing year", min_value=1995, max_value=cy, value=max(cy - 5, 1995))
km = st.sidebar.number_input("Kilometres driven", min_value=0, max_value=500_000, value=50_000, step=1_000)
fuel = st.sidebar.selectbox("Fuel", opts["fuel"])
transmission = st.sidebar.selectbox("Transmission", opts["transmission"])
seller_type = st.sidebar.selectbox("Seller type", opts["seller_type"])
owner_label = st.sidebar.selectbox("Ownership", list(D.OWNER_LABELS.values()))
owner_num = {v: k for k, v in D.OWNER_LABELS.items()}[owner_label]
asking = st.sidebar.number_input("Asking price (₹)", min_value=10_000, max_value=50_000_000, value=500_000, step=10_000)
annual_km = st.sidebar.slider("How much will YOU drive per year? (km)", 3_000, 30_000, 12_000, step=1_000)

# ---------------------------------------------------------------- computation
params = dict(brand=brand, model=model_name, year=int(year), km_driven=float(km), fuel=fuel,
              transmission=transmission, seller_type=seller_type, owner_num=owner_num)
row = D.build_input_row(**params, current_year=cy)
age = max(cy - int(year), 0)

fair = M.predict_price(bundle, row, cy)
verdict = R.price_verdict(asking, fair["low"], fair["mid"], fair["high"])
flags = R.check_flags(age, km, owner_num, asking, fair["low"], fuel)
score, score_label = R.reality_score(flags, verdict["penalty"])
maint = MT.estimate_maintenance(fair["mid"], age, km, fuel, transmission, annual_km, years=3)
maint_total = int(maint["Total"].sum())
moves = M.what_moves_price(bundle, params, cy)

# ---------------------------------------------------------------- header
st.title("🚗 Used-Car Reality Check")
st.caption("Is this used car priced fairly? What could go wrong? What will it cost to own? "
           "Enter the details in the sidebar - results update instantly.")

if bundle["source"] == "synthetic":
    st.warning(
        "**Demo mode:** the model was trained on *synthetic* data because `data/cars.csv` was not found. "
        "Prices are illustrative only. Add a real dataset (see README) and retrain for real estimates."
    )

# ---------------------------------------------------------------- headline numbers
c1, c2, c3, c4 = st.columns(4)
c1.metric("Fair price range", f"{inr(fair['low'])} - {inr(fair['high'])}")
c2.metric("Model estimate", inr(fair["mid"]))
c3.metric("Asking price", inr(asking), f"{verdict['diff_pct']:+.1f}% vs estimate", delta_color="inverse")
c4.metric("Reality score", f"{score}/100", score_label, delta_color="off")

st.markdown(
    f"<div class='verdict {verdict['level']}'><b>{verdict['label']}.</b> {verdict['text']}</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- flags + cost
left, right = st.columns(2)

with left:
    st.subheader("🚩 Red flags")
    for f in flags:
        msg = f"**{f.title}** - {f.detail}"
        {"high": st.error, "medium": st.warning, "low": st.info, "ok": st.success}[f.level](msg)

with right:
    st.subheader("🔧 Next 3 years: estimated upkeep")
    st.bar_chart(maint.set_index("Year")[["Routine", "Big-ticket"]], height=260)
    shown = maint.copy()
    for col in ["Routine", "Big-ticket", "Total"]:
        shown[col] = shown[col].map(inr)
    st.dataframe(shown, hide_index=True, width="stretch")
    t1, t2 = st.columns(2)
    t1.metric("3-year upkeep (estimate)", inr(maint_total))
    t2.metric("Price + 3-year upkeep", inr(asking + maint_total))
    st.caption(f"Segment assumed: **{MT.tier_for(fair['mid'])}** (from the fair price). "
               "Upkeep figures are rule-of-thumb estimates, not workshop quotes.")

# ---------------------------------------------------------------- explainability
st.subheader("🔍 What moves the price?")
st.caption("Estimated change in the fair price if one detail were different (everything else unchanged).")
mv = pd.DataFrame(moves, columns=["If the car had...", "Change in fair price"])
mv["Change in fair price"] = mv["Change in fair price"].map(lambda x: ("+" if x > 0 else "") + inr(x))
st.dataframe(mv, hide_index=True, width="stretch")

with st.expander("✅ Before you pay: verification checklist"):
    for item in R.CHECKLIST:
        st.markdown(f"- {item}")

with st.expander("📊 How good is the price model?"):
    m = bundle["metrics"]
    a, b, c, d = st.columns(4)
    a.metric("Training rows", f"{m['rows']:,}")
    b.metric("Typical error", f"{m['median_error_pct']:.1f}%")
    c.metric("R²", f"{m['r2']:.2f}")
    d.metric("80% range coverage", f"{m['range_coverage_pct']:.0f}%")
    st.caption("Measured on cars the model never saw during training. "
               "'Typical error' = median absolute % difference from the real listing price.")
    imp = pd.Series(bundle["importance"], name="Share of predictive power (%)")
    st.bar_chart(imp)

with st.expander("⚠️ Assumptions & limitations"):
    st.markdown(
        """
- Prices come from a model trained on past listings, adjusted by a small yearly inflation factor. They are
  **estimates**, not offers. Real prices depend on condition, location, variant and negotiation.
- Red flags use only the details you enter. This tool **cannot verify** accident, flood, service or legal
  history - always inspect the car and its documents.
- Maintenance costs are a transparent rule-based table (see `src/maintenance.py`), not real workshop data.
- Unknown / rare models fall back to brand-level patterns and will be less accurate.
        """
    )
