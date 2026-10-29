
from pathlib import Path
from datetime import date

import joblib
import pandas as pd
import streamlit as st

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "logicast_model.joblib"

st.set_page_config(
    page_title="LogiCast | Delivery Risk",
    page_icon="🚚",
    layout="wide"
)

st.title("🚚 LogiCast")
st.subheader("Smart Logistics & Delivery Risk Prediction")
st.write(
    "Enter order details to estimate the risk of late delivery."
)

# Load the saved model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

# Read category options from the fitted model's encoder
encoder = (
    model.named_steps["preprocessor"]
    .named_transformers_["cat"]
)

shipping_modes, regions, categories, markets = encoder.categories_

st.info(
    "This is an educational ML prototype. "
    "Predictions are estimates, not guaranteed delivery outcomes."
)

with st.form("delivery_form"):
    st.subheader("Order Details")

    col1, col2 = st.columns(2)

    with col1:
        shipping_mode = st.selectbox(
            "Shipping Mode",
            shipping_modes.tolist()
        )

        region = st.selectbox(
            "Order Region",
            regions.tolist()
        )

        category = st.selectbox(
            "Product Category",
            categories.tolist()
        )

        market = st.selectbox(
            "Market",
            markets.tolist()
        )

    with col2:
        scheduled_days = st.number_input(
            "Scheduled Shipping Days",
            min_value=0,
            max_value=10,
            value=3,
            step=1
        )

        order_date = st.date_input(
            "Order Date",
            value=date.today()
        )

        quantity = st.number_input(
            "Order Item Quantity",
            min_value=1,
            max_value=5,
            value=1,
            step=1
        )

        product_price = st.number_input(
            "Product Price",
            min_value=0.0,
            max_value=10000.0,
            value=100.0,
            step=10.0
        )

    submitted = st.form_submit_button(
        "Predict Delivery Risk",
        type="primary",
        use_container_width=True
    )

if submitted:
    day_of_week = order_date.weekday()
    month = order_date.month
    day = order_date.day
    is_weekend = int(day_of_week >= 5)

    # Match the exact feature names and order used in training
    input_data = pd.DataFrame([{
        "Days for shipment (scheduled)": scheduled_days,
        "Order Day of Week": day_of_week,
        "Order Month": month,
        "Order Day": day,
        "Is Weekend": is_weekend,
        "Order Item Quantity": quantity,
        "Order Item Product Price": product_price,
        "Shipping Mode": shipping_mode,
        "Order Region": region,
        "Category Name": category,
        "Market": market
    }])

    prediction = int(model.predict(input_data)[0])

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ The model predicts a risk of late delivery.")
    else:
        st.success("✅ The model predicts no late-delivery risk.")

    # Display estimated probability, not a guarantee
    probabilities = model.predict_proba(input_data)[0]
    classes = model.named_steps["classifier"].classes_
    late_index = list(classes).index(1)
    late_probability = float(probabilities[late_index])

    st.metric(
        "Estimated Late-Delivery Probability",
        f"{late_probability:.1%}"
    )

    st.caption(
        "This probability is model-estimated and may not be "
        "well calibrated. Do not use it as a guaranteed outcome."
    )
