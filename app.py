
import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

from prediction_storage import (
    save_prediction,
    get_prediction_history,
    clear_prediction_history
)


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="E-commerce Return Analytics",
    page_icon="📦",
    layout="wide"
)


# --------------------------------------------------
# 2. LOAD SAVED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/random_forest_model.pkl")


model = load_model()


# --------------------------------------------------
# 3. DASHBOARD HEADER
# --------------------------------------------------

st.title("📦 E-commerce Return Prediction")

st.markdown(
    "### Predictive Analytics & Order Risk Dashboard"
)

st.write(
    "Evaluate the estimated likelihood of an e-commerce "
    "order being returned using a trained Random Forest model."
)

st.info(
    "This application generates experimental predictions "
    "from historical e-commerce data. Predicted outcomes "
    "are not confirmed customer returns."
)

st.divider()


# --------------------------------------------------
# 4. ORDER INPUT FORM
# --------------------------------------------------

st.header("🛒 New Order Prediction")

with st.form("order_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Product and Transaction Details")

        quantity = st.number_input(
            "Quantity",
            min_value=1,
            max_value=5,
            value=1,
            step=1
        )

        discount_pct = st.number_input(
            "Discount (%)",
            min_value=0.0,
            max_value=40.0,
            value=10.0,
            step=1.0
        ) / 100

        unit_price_usd = st.number_input(
            "Unit Price (USD)",
            min_value=2.5,
            max_value=527.2,
            value=45.0,
            step=1.0
        )

        weight_kg = st.number_input(
            "Product Weight (kg)",
            min_value=0.1,
            max_value=15.5,
            value=1.5,
            step=0.1
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Mobile Money",
                "Card",
                "Pay on Delivery",
                "Bank Transfer"
            ]
        )

        currency = st.selectbox(
            "Currency",
            [
                "USD", "NGN", "KES", "ZAR", "EGP",
                "GHS", "TZS", "RWF", "MAD"
            ]
        )

    with col2:

        st.subheader("Product and Customer Information")

        product_category = st.selectbox(
            "Product Category",
            [
                "Fashion & Apparel",
                "Electronics",
                "Home & Living",
                "Beauty & Personal Care",
                "Fast-Moving Groceries"
            ]
        )

        supplier_tier = st.selectbox(
            "Supplier Tier",
            [
                "Tier_1_Verified",
                "Tier_2_Regional",
                "Tier_3_CrossBorder"
            ]
        )

        customer_region = st.selectbox(
            "Customer Region",
            [
                "West Africa",
                "East Africa",
                "North Africa",
                "Southern Africa",
                "Unknown Region"
            ]
        )

        acquisition_channel = st.selectbox(
            "Acquisition Channel",
            [
                "Instagram/TikTok",
                "Organic Search",
                "Referral",
                "Paid Ads",
                "WhatsApp Commerce",
                "Unknown Channel"
            ]
        )

    submitted = st.form_submit_button(
        "🔍 Predict Return Risk",
        use_container_width=True
    )


# --------------------------------------------------
# 5. GENERATE AND SAVE PREDICTION
# --------------------------------------------------

if submitted:

    new_order = pd.DataFrame([{
        "quantity": quantity,
        "discount_pct": discount_pct,
        "unit_price_usd": unit_price_usd,
        "weight_kg": weight_kg,
        "payment_method": payment_method,
        "currency": currency,
        "product_category": product_category,
        "supplier_tier": supplier_tier,
        "customer_region": customer_region,
        "acquisition_channel": acquisition_channel
    }])

    prediction = model.predict(new_order)[0]

    probability = model.predict_proba(new_order)[0][1]

    predicted_outcome = (
        "Returned" if prediction == 1 else "Completed"
    )

    record = {
        "Prediction Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Quantity": quantity,
        "Discount (%)": round(discount_pct * 100, 2),
        "Unit Price (USD)": unit_price_usd,
        "Weight (kg)": weight_kg,
        "Payment Method": payment_method,
        "Currency": currency,
        "Product Category": product_category,
        "Supplier Tier": supplier_tier,
        "Customer Region": customer_region,
        "Acquisition Channel": acquisition_channel,
        "Return Probability (%)": round(probability * 100, 2),
        "Predicted Outcome": predicted_outcome
    }

    # Keep the latest result available in the current session
    st.session_state.latest_prediction = {
        "outcome": predicted_outcome,
        "probability": probability
    }

    # Save the prediction permanently in PostgreSQL
    try:

        save_prediction(record)

        st.success(
            "Prediction generated and successfully saved to PostgreSQL."
        )

    except Exception as error:

        st.error(
            f"The prediction was generated, but could not be saved "
            f"to PostgreSQL. Details: {error}"
        )


# --------------------------------------------------
# 6. LATEST PREDICTION
# --------------------------------------------------

if "latest_prediction" in st.session_state:

    latest = st.session_state.latest_prediction

    st.divider()
    st.header("Latest Prediction")

    col1, col2 = st.columns(2)

    col1.metric(
        "Estimated Return Probability",
        f"{latest['probability']:.2%}"
    )

    col2.metric(
        "Predicted Outcome",
        latest["outcome"]
    )

    st.progress(float(latest["probability"]))

    if latest["outcome"] == "Returned":

        st.error("Predicted Outcome: Returned")

    else:

        st.success("Predicted Outcome: Completed")

    st.caption(
        "The probability is a model estimate, not a guarantee. "
        "The classification uses a default threshold of 50%."
    )


# --------------------------------------------------
# 7. RETRIEVE PREDICTION HISTORY FROM POSTGRESQL
# --------------------------------------------------

st.divider()
st.header("📊 Prediction Analytics")

try:

    history_df = get_prediction_history()

except Exception as error:

    st.error(
        f"Unable to retrieve prediction history from PostgreSQL: {error}"
    )

    history_df = pd.DataFrame()


# --------------------------------------------------
# 8. ANALYTICS DASHBOARD
# --------------------------------------------------

if not history_df.empty:

    total_predictions = len(history_df)

    returned_predictions = (
        history_df["Predicted Outcome"] == "Returned"
    ).sum()

    completed_predictions = (
        history_df["Predicted Outcome"] == "Completed"
    ).sum()

    average_probability = history_df[
        "Return Probability (%)"
    ].mean()

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Orders Tested",
        total_predictions
    )

    col2.metric(
        "Predicted Returns",
        returned_predictions
    )

    col3.metric(
        "Predicted Completed",
        completed_predictions
    )

    col4.metric(
        "Average Return Probability",
        f"{average_probability:.2f}%"
    )

    st.divider()

    # PREDICTION DISTRIBUTION

    st.subheader("Prediction Outcome Distribution")

    outcome_counts = (
        history_df["Predicted Outcome"]
        .value_counts()
        .reindex(["Returned", "Completed"], fill_value=0)
    )

    outcome_chart = pd.DataFrame({
        "Number of Orders": outcome_counts
    })

    st.bar_chart(outcome_chart)

    st.caption(
        "This chart shows model classifications, "
        "not actual confirmed order outcomes."
    )

    # RETURN PROBABILITY DISTRIBUTION

    st.subheader("Return Probability Distribution")

    probability_chart = pd.DataFrame({
        "Return Probability (%)":
            history_df["Return Probability (%)"]
    })

    st.bar_chart(
        probability_chart,
        x=None,
        y="Return Probability (%)"
    )

    # PAYMENT METHOD ANALYSIS

    st.subheader("Predictions by Payment Method")

    payment_analysis = (
        history_df.groupby(
            ["Payment Method", "Predicted Outcome"]
        )
        .size()
        .unstack(fill_value=0)
    )

    st.bar_chart(payment_analysis)

    st.caption(
        "These are counts of predictions in your test history. "
        "They do not establish actual return rates by payment method."
    )

    # PREDICTION HISTORY

    st.divider()
    st.subheader("📋 Recorded Prediction History")

    st.dataframe(
        history_df.drop(columns=["Prediction ID"]),
        use_container_width=True,
        hide_index=True
    )

    # CSV DOWNLOAD

    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History (CSV)",
        data=csv_data,
        file_name="ecommerce_prediction_history.csv",
        mime="text/csv",
        use_container_width=True
    )

    # CLEAR HISTORY

    if st.button("Clear Prediction History"):

        try:

            clear_prediction_history()

            st.session_state.pop("latest_prediction", None)

            st.success(
                "Prediction history has been cleared from PostgreSQL."
            )

            st.rerun()

        except Exception as error:

            st.error(
                f"Unable to clear prediction history: {error}"
            )

else:

    st.info(
        "No predictions have been recorded yet. "
        "Enter an order above and click Predict Return Risk "
        "to populate the analytics dashboard."
    )


# --------------------------------------------------
# 9. PROJECT INFORMATION
# --------------------------------------------------

st.divider()

with st.expander("About this project"):

    st.write(
        """
        **Project:** E-commerce Return Prediction

        **Model:** Random Forest Classifier

        **Prediction target:** Returned versus Completed

        **Development tools:** Python, Pandas, Scikit-learn,
        PostgreSQL and Streamlit.

        **Purpose:** Demonstrate how historical e-commerce
        transaction data can be used to build an experimental
        order-return prediction system.

        **Storage:** Prediction records are stored in PostgreSQL
        and retrieved for the analytics dashboard.
        """
    )


st.caption(
    "E-commerce Predictive Analytics Project | "
    "Random Forest Classification | Experimental application"
)
