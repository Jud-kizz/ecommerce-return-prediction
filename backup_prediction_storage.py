
import pandas as pd
from sqlalchemy import text

from db_connection import get_db_engine


# --------------------------------------------------
# 1. SAVE A NEW PREDICTION
# --------------------------------------------------

def save_prediction(record):

    engine = get_db_engine()

    query = text("""
        INSERT INTO public.prediction_history (
            quantity,
            discount_pct,
            unit_price_usd,
            weight_kg,
            payment_method,
            currency,
            product_category,
            supplier_tier,
            customer_region,
            acquisition_channel,
            return_probability,
            predicted_outcome
        )
        VALUES (
            :quantity,
            :discount_pct,
            :unit_price_usd,
            :weight_kg,
            :payment_method,
            :currency,
            :product_category,
            :supplier_tier,
            :customer_region,
            :acquisition_channel,
            :return_probability,
            :predicted_outcome
        )
    """)

    parameters = {
        "quantity": int(record["Quantity"]),
        "discount_pct": float(record["Discount (%)"]) / 100,
        "unit_price_usd": float(record["Unit Price (USD)"]),
        "weight_kg": float(record["Weight (kg)"]),
        "payment_method": record["Payment Method"],
        "currency": record["Currency"],
        "product_category": record["Product Category"],
        "supplier_tier": record["Supplier Tier"],
        "customer_region": record["Customer Region"],
        "acquisition_channel": record["Acquisition Channel"],
        "return_probability": (
            float(record["Return Probability (%)"]) / 100
        ),
        "predicted_outcome": record["Predicted Outcome"]
    }

    with engine.begin() as connection:
        connection.execute(query, parameters)


# --------------------------------------------------
# 2. RETRIEVE ALL SAVED PREDICTIONS
# --------------------------------------------------

def get_prediction_history():

    engine = get_db_engine()

    query = """
        SELECT
            prediction_id AS "Prediction ID",
            prediction_timestamp AS "Prediction Time",
            quantity AS "Quantity",
            discount_pct * 100 AS "Discount (%)",
            unit_price_usd AS "Unit Price (USD)",
            weight_kg AS "Weight (kg)",
            payment_method AS "Payment Method",
            currency AS "Currency",
            product_category AS "Product Category",
            supplier_tier AS "Supplier Tier",
            customer_region AS "Customer Region",
            acquisition_channel AS "Acquisition Channel",
            return_probability * 100 AS "Return Probability (%)",
            predicted_outcome AS "Predicted Outcome"
        FROM public.prediction_history
        ORDER BY prediction_timestamp DESC, prediction_id DESC
    """

    with engine.connect() as connection:
        history_df = pd.read_sql(
            text(query),
            connection
        )

    return history_df


# --------------------------------------------------
# 3. DELETE ALL SAVED PREDICTIONS
# --------------------------------------------------

def clear_prediction_history():

    engine = get_db_engine()

    query = text("""
        DELETE FROM public.prediction_history
    """)

    with engine.begin() as connection:
        connection.execute(query)
