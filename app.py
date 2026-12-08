
from pathlib import Path
from datetime import date

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "logicast_model.joblib"
INSIGHTS_DIR = BASE_DIR / "data" / "insights"

SHIPPING_STATS_PATH = INSIGHTS_DIR / "shipping_mode_late_rate.csv"
FEATURE_IMPORTANCE_PATH = INSIGHTS_DIR / "feature_importance.csv"

DATASET_ROWS = 180519
DATASET_COLUMNS = 53

# Notebook Random Forest test metrics
ACCURACY = 0.6991
PRECISION = 0.8502
RECALL = 0.5476
F1_SCORE = 0.6662

SCHEDULED_DAYS = [0, 1, 2, 4]

st.set_page_config(
    page_title="LogiCast | Delivery Intelligence",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -1px;
    }

    .subtitle {
        color: #9CA3AF;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.06);
        border: 1px solid rgba(128,128,128,0.15);
        padding: 14px;
        border-radius: 12px;
    }

    .stButton button {
        border-radius: 9px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL AND INSIGHTS
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_insights():
    shipping = pd.read_csv(SHIPPING_STATS_PATH)
    importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    return shipping, importance


try:
    model = load_model()

    encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["cat"]
    )

    shipping_modes, regions, categories, markets = encoder.categories_

    shipping_stats, feature_importance = load_insights()

except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🚚 LogiCast")
    st.caption("DELIVERY INTELLIGENCE PLATFORM")

    st.divider()

    st.markdown("### Dataset Overview")

    st.metric("Total Records", f"{DATASET_ROWS:,}")
    st.metric("Dataset Columns", DATASET_COLUMNS)

    st.divider()

    st.markdown("### Model Performance")

    st.caption("Random Forest | Notebook test evaluation")

    st.metric("Accuracy", f"{ACCURACY:.2%}")
    st.metric("Precision", f"{PRECISION:.2%}")
    st.metric("Recall", f"{RECALL:.2%}")
    st.metric("F1 Score", f"{F1_SCORE:.2%}")

    st.divider()

    st.markdown("### Technology")

    st.write("• Python")
    st.write("• Streamlit")
    st.write("• Pandas")
    st.write("• Scikit-learn")
    st.write("• Random Forest")

    st.divider()

    st.markdown(
        "[View Source Code on GitHub](https://github.com/anmolsinghparihar/LogiCast)"
    )

    st.caption("Built as a machine learning portfolio project.")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🚚 LogiCast</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Smart Logistics & Delivery Risk Prediction Platform'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Analyze shipment information, estimate delivery risk, "
    "and explore logistics patterns using machine learning."
)


# --------------------------------------------------
# TABS
# --------------------------------------------------

predict_tab, insights_tab, about_tab = st.tabs([
    "Predict",
    "Insights",
    "About the Model"
])


# ==================================================
# TAB 1: PREDICT
# ==================================================

with predict_tab:

    st.markdown("### Predict Delivery Risk")

    st.write(
        "Enter shipment information or try one of the "
        "example orders to generate a model prediction."
    )

    # Quick-start examples
    st.markdown("#### Quick Start")

    example_col1, example_col2 = st.columns(2)

    with example_col1:
        if st.button(
            "First Class | 1 Day",
            use_container_width=True
        ):
            st.session_state["shipping_mode"] = "First Class"
            st.session_state["scheduled_days"] = 1

    with example_col2:
        if st.button(
            "Standard Class | 4 Days",
            use_container_width=True
        ):
            st.session_state["shipping_mode"] = "Standard Class"
            st.session_state["scheduled_days"] = 4

    # Initialize widget state before widgets are created
    st.session_state.setdefault(
        "shipping_mode",
        shipping_modes.tolist()[0]
    )

    st.session_state.setdefault(
        "scheduled_days",
        2
    )

    st.divider()

    with st.form("delivery_form"):

        st.markdown("#### Shipment Details")

        col1, col2 = st.columns(2)

        with col1:

            shipping_mode = st.selectbox(
                "Shipping Mode",
                shipping_modes.tolist(),
                key="shipping_mode"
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

            scheduled_days = st.selectbox(
                "Scheduled Shipping Days",
                SCHEDULED_DAYS,
                key="scheduled_days"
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

        # Preserve the exact training feature names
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

        try:

            prediction = int(model.predict(input_data)[0])

            probabilities = model.predict_proba(input_data)[0]

            classes = model.named_steps["classifier"].classes_

            late_index = list(classes).index(1)

            model_score = float(probabilities[late_index])

            st.divider()

            st.markdown("### Prediction Result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Late-Delivery Model Score",
                    f"{model_score:.1%}"
                )

            with result_col2:

                st.metric(
                    "Model Classification",
                    "Late Risk" if prediction == 1 else "No Late Risk"
                )

            st.markdown("#### Model Score")

            st.progress(
                int(model_score * 100)
            )

            # Transparent descriptive score bands
            if model_score < 0.33:

                st.success(
                    "LOW SCORE — The model assigns a relatively "
                    "lower late-delivery score to this shipment."
                )

            elif model_score < 0.66:

                st.warning(
                    "MEDIUM SCORE — The model assigns a moderate "
                    "late-delivery score to this shipment."
                )

            else:

                st.error(
                    "HIGH SCORE — The model assigns a relatively "
                    "higher late-delivery score to this shipment."
                )

            st.caption(
                "The score is the model's estimated output, not a "
                "calibrated probability. Score bands are descriptive "
                "and are not independently validated risk thresholds."
            )

            with st.expander("View submitted shipment information"):

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==================================================
# TAB 2: INSIGHTS
# ==================================================

with insights_tab:

    st.markdown("### Logistics Data Insights")

    st.write(
        "Explore patterns from the DataCo Supply Chain dataset "
        "and the trained Random Forest model."
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric("Total Orders", f"{DATASET_ROWS:,}")

    with metric2:
        st.metric("Overall Late Rate", "54.83%")

    with metric3:
        st.metric("Shipping Modes", len(shipping_stats))

    st.divider()

    st.markdown("#### Late Delivery Rate by Shipping Mode")

    chart_data = shipping_stats.set_index(
        "Shipping Mode"
    )["late_rate"]

    st.bar_chart(
        chart_data,
        y_label="Late Delivery Rate (%)",
        x_label="Shipping Mode"
    )

    st.dataframe(
        shipping_stats.rename(columns={
            "Shipping Mode": "Shipping Mode",
            "total_orders": "Total Orders",
            "late_rate": "Late Rate (%)"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("#### Random Forest Feature Importance")

    st.write(
        "Importance scores are aggregated across the original "
        "11 input features. Higher values indicate greater "
        "contribution to the fitted forest's impurity-based "
        "importance measure."
    )

    importance_chart = (
        feature_importance
        .sort_values("importance", ascending=True)
        .set_index("feature")["importance"]
    )

    st.bar_chart(
        importance_chart,
        x_label="Aggregated Feature Importance",
        y_label="Input Feature"
    )

    st.caption(
        "Feature importance is model-specific and does not establish "
        "causation or the direction of a feature's effect."
    )


# ==================================================
# TAB 3: ABOUT THE MODEL
# ==================================================

with about_tab:

    st.markdown("### About LogiCast")

    st.write(
        "LogiCast is a machine learning application designed "
        "to estimate late-delivery risk using historical "
        "supply chain information."
    )

    st.divider()

    st.markdown("#### Model Architecture")

    st.write("**Algorithm:** Random Forest Classifier")

    st.write("**Pipeline:**")

    st.code(
        "Shipment Data\n"
        "     |\n"
        "     v\n"
        "ColumnTransformer\n"
        "     |\n"
        "     v\n"
        "StandardScaler + OneHotEncoder\n"
        "     |\n"
        "     v\n"
        "Random Forest Classifier\n"
        "     |\n"
        "     v\n"
        "Late Delivery Prediction",
        language="text"
    )

    st.markdown("#### Model Input Features")

    feature_list = [
        "Days for shipment (scheduled)",
        "Order Day of Week",
        "Order Month",
        "Order Day",
        "Is Weekend",
        "Order Item Quantity",
        "Order Item Product Price",
        "Shipping Mode",
        "Order Region",
        "Category Name",
        "Market"
    ]

    st.dataframe(
        pd.DataFrame({
            "No.": range(1, len(feature_list) + 1),
            "Feature": feature_list
        }),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("#### Evaluation Results")

    evaluation = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score"
        ],
        "Score": [
            f"{ACCURACY:.2%}",
            f"{PRECISION:.2%}",
            f"{RECALL:.2%}",
            f"{F1_SCORE:.2%}"
        ]
    })

    st.dataframe(
        evaluation,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Notebook evaluation on 36,104 test records. "
        "These reported metrics describe the notebook evaluation "
        "and have not been independently recomputed from the "
        "deployed model artifact."
    )

    st.divider()

    st.markdown("#### Dataset Information")

    st.write("**Dataset:** DataCo Supply Chain Dataset")

    st.write(f"**Records:** {DATASET_ROWS:,}")

    st.write(f"**Original Columns:** {DATASET_COLUMNS}")

    st.write("**Target:** Late_delivery_risk")

    st.divider()

    st.markdown("#### Limitations")

    st.write(
        """
        - Predictions are estimates, not guaranteed delivery outcomes.
        - Model scores are not calibrated probabilities.
        - Performance depends on the quality and distribution of training data.
        - Feature importance does not imply causation.
        - The model uses 11 selected shipment features.
        """
    )

    st.divider()

    st.markdown(
        "[GitHub Repository](https://github.com/anmolsinghparihar/LogiCast)"
    )

    st.caption(
        "LogiCast | Machine Learning Portfolio Project"
    )
