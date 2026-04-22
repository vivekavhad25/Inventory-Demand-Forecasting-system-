import numpy as np
import pandas as pd
import streamlit as st
import joblib
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Demand Forecasting", page_icon="📦", layout="centered")

# ── Load saved model & scaler ─────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("❌ `model.pkl` or `scaler.pkl` not found. Place them in the same folder as app.py.")
    st.stop()

# Top 10 feature order must match training exactly
TOP10 = [
    'inventory_util',
    'demand_supply_gap',
    'Units Ordered',
    'Inventory Level',
    'Price',
    'effective_price',
    'Competitor Pricing',
    'price_ratio',
    'month',
    'Category',
]

CATEGORIES = ["Clothing", "Electronics", "Furniture", "Groceries", "Toys"]

def encode_category(val):
    le = LabelEncoder()
    le.fit(CATEGORIES)
    return int(le.transform([val])[0])

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("📦 Inventory Demand Forecasting")
st.markdown("Enter the values below and click **Predict** to forecast units sold.")
st.divider()

st.subheader("📦 Inventory")
c1, c2 = st.columns(2)
inv_level   = c1.number_input("Inventory Level",  min_value=50,  max_value=500, value=250, step=10)
units_order = c2.number_input("Units Ordered",    min_value=20,  max_value=200, value=100, step=5)

st.subheader("💰 Pricing")
c1, c2, c3 = st.columns(3)
price      = c1.number_input("Price (₹)",            min_value=10.0,  max_value=100.0, value=50.0, step=0.5)
discount   = c2.number_input("Discount (%)",          min_value=0,     max_value=20,    value=5,    step=1)
comp_price = c3.number_input("Competitor Price (₹)",  min_value=5.0,   max_value=105.0, value=55.0, step=0.5)

st.subheader("🗓️ Time & Category")
c1, c2 = st.columns(2)
month    = c1.selectbox("Month", list(range(1, 13)),
                        format_func=lambda m: ["Jan","Feb","Mar","Apr","May","Jun",
                                               "Jul","Aug","Sep","Oct","Nov","Dec"][m-1])
category = c2.selectbox("Category", CATEGORIES)

st.divider()

if st.button("🔮 Predict Demand", use_container_width=True, type="primary"):

    # Compute engineered features from raw inputs
    effective_price   = price * (1 - discount / 100)
    price_ratio       = price / (comp_price + 1e-5)

    # inventory_util and demand_supply_gap need Units Sold as input —
    # since we're predicting it, we use Inventory Level as a proxy (50% sell-through)
    units_sold_est    = inv_level * 0.5
    inventory_util    = units_sold_est / (inv_level + 1e-5)
    demand_supply_gap = units_order - units_sold_est

    input_row = pd.DataFrame([{
        'inventory_util':    inventory_util,
        'demand_supply_gap': demand_supply_gap,
        'Units Ordered':     units_order,
        'Inventory Level':   inv_level,
        'Price':             price,
        'effective_price':   effective_price,
        'Competitor Pricing': comp_price,
        'price_ratio':       price_ratio,
        'month':             month,
        'Category':          encode_category(category),
    }])[TOP10]  # enforce exact column order

    prediction = model.predict(scaler.transform(input_row))[0]
    prediction = max(0, round(prediction))

    st.success(f"### 🎯 Predicted Units Sold: **{prediction}**")

    with st.expander("See all feature values used"):
        st.dataframe(pd.DataFrame({
            "Feature": TOP10,
            "Value": [
                round(inventory_util, 4),
                round(demand_supply_gap, 1),
                units_order,
                inv_level,
                price,
                round(effective_price, 2),
                comp_price,
                round(price_ratio, 4),
                month,
                encode_category(category),
            ]
        }), hide_index=True, use_container_width=True)
