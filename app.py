"""House price predictor web app.

Run from the project root (after `python -m src.train`):
    streamlit run app.py
"""

import json

import pandas as pd
import streamlit as st

from src.evaluate import format_inr
from src.predict import load_model, make_flat, predict_price
from src.preprocessing import AMENITIES, CITIES, REPORTS_DIR, clean_data, load_data

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_listings():
    return clean_data(load_data())


@st.cache_data
def get_typical_error():
    """Median % error of the final model on the locked test set (from training)."""
    metrics = json.loads((REPORTS_DIR / "test_metrics.json").read_text())
    return metrics["median_pct_error"] / 100


model = get_model()
listings = get_listings()
typical_error = get_typical_error()

st.markdown(
    """
    <style>
      .price-card {background: linear-gradient(135deg, #1e3a5f, #2e6b8a); color: white;
                   border-radius: 18px; padding: 28px 32px; margin-bottom: 18px;}
      .price-card .label {font-size: 1.05rem; opacity: .85;}
      .price-card .price {font-size: 3.2rem; font-weight: 800; line-height: 1.15;}
      .price-card .range {font-size: 1.05rem; opacity: .9;}
      .verdict {border-radius: 14px; padding: 18px 24px; font-size: 1.35rem; font-weight: 700;}
      .over {background: #fde8e8; color: #b42318;}
      .fair {background: #fef6e0; color: #93600a;}
      .deal {background: #e3f6ea; color: #17733a;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🏠 House Price Predictor")
st.caption(
    "Estimates a flat's price from about 29,000 real listings in six Indian metro cities "
    "(Kaggle, scraped around 2020). It is a learning project, not financial advice."
)

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.subheader("Tell us about the flat")
    city = st.selectbox("City", CITIES, index=CITIES.index("Bangalore"))

    city_rows = listings[listings["City"] == city]
    counts = city_rows["Location"].str.strip().value_counts()
    localities = sorted(counts[counts >= 5].index)
    default = "Electronic City Phase 1" if "Electronic City Phase 1" in localities else localities[0]
    location = st.selectbox("Locality", localities, index=localities.index(default))

    c1, c2 = st.columns(2)
    area = c1.number_input("Area (sq ft)", min_value=300, max_value=10000, value=1100, step=50)
    bhk = c2.selectbox("BHK", [1, 2, 3, 4, 5], index=1)
    resale = st.radio("Type", ["New", "Resale"], horizontal=True) == "Resale"

    with st.expander("Amenities (optional)"):
        mentioned = st.checkbox("The listing mentions amenities")
        chosen = st.multiselect(
            "Amenities the flat has",
            AMENITIES,
            default=["CarParking", "PowerBackup", "24X7Security", "LiftAvailable"],
            disabled=not mentioned,
        )

    asking_lakh = st.number_input(
        "Asking price (₹ lakh, optional)", min_value=0.0, value=0.0, step=1.0
    )

flat = make_flat(city, location, area, bhk, int(resale), chosen if mentioned else None)
price = predict_price(model, flat)
low, high = price * (1 - typical_error), price * (1 + typical_error)

with right:
    st.markdown(
        f"""
        <div class="price-card">
          <div class="label">Predicted price · {bhk} BHK · {area:,} sq ft · {location}, {city}</div>
          <div class="price">{format_inr(price)}</div>
          <div class="range">Likely range {format_inr(low)} – {format_inr(high)}
          (typical model error ±{typical_error:.0%})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Price per sq ft", f"₹{price / area:,.0f}")
    same = city_rows[city_rows["Location"].str.strip() == location]
    m2.metric("Listings in this locality", f"{len(same):,}")
    m3.metric("Locality median", format_inr(same["Price"].median()))

    if asking_lakh > 0:
        asking = asking_lakh * 100_000
        if asking > high:
            css, text = "over", f"🔴 Looks overpriced: {format_inr(asking - price)} above our estimate"
        elif asking < low:
            css, text = "deal", f"🟢 Looks like a good deal: {format_inr(price - asking)} below our estimate"
        else:
            css, text = "fair", "🟡 Fair price: within the model's normal error range"
        st.markdown(f'<div class="verdict {css}">{text}</div>', unsafe_allow_html=True)

    st.markdown("##### Price per sq ft in this locality (real listings, middle 90%)")
    per_sqft = same["Price"] / same["Area"]
    # keep the middle 90% so one extreme listing does not squash the chart
    per_sqft = per_sqft[per_sqft.between(per_sqft.quantile(0.05), per_sqft.quantile(0.95))]
    bins = pd.cut(per_sqft, bins=10)
    counts_per_bin = per_sqft.groupby(bins, observed=False).size()
    chart = pd.DataFrame(
        {
            "₹ per sq ft": [round(interval.mid) for interval in counts_per_bin.index],
            "Listings": counts_per_bin.values,
        }
    )
    st.bar_chart(chart, x="₹ per sq ft", y="Listings", color="#2e6b8a", height=230)
