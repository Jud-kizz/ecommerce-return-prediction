import pandas as pd
from sqlalchemy import text

from db_connection import get_db_engine


TABLE_NAME = "public.prediction_history_detailed"


def save_prediction(record):
    """Save one prediction and its input features to Neon PostgreSQL."""
    engine = get_db_engine()

    query = text(f"""
        INSERT INTO {TABLE_NAME} (
            quantity, discount_pct, unit_price_usd, weight_kg,
            payment_method, currency, product_category, supplier_tier,
            customer_region, acquisition_channel, return_probability,
            predicted_outcome
        )
        VALUES (
            :quantity, :discount_pct, :unit_price_usd, :weight_kg,
            :payment_method, :currency, :product_category, :supplier_tier,
            :customer_region, :acquisition_channel, :return_probability,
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
        "return_probability": float(record["Return Probability (%)"]) / 100,
        "predicted_outcome": record["Predicted Outcome"]
    }

    with engine.begin() as connection:
        connection.execute(query, parameters)


def get_prediction_history():
    """Load saved predictions using the column names expected by the app."""
    engine = get_db_engine()

    query = text(f"""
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
        FROM {TABLE_NAME}
        ORDER BY prediction_timestamp DESC, prediction_id DESC
    """)

    with engine.connect() as connection:
        return pd.read_sql(query, connection)


def clear_prediction_history():
    """Delete all saved predictions and return the number of deleted rows."""
    engine = get_db_engine()
    with engine.begin() as connection:
        result = connection.execute(
            text(f"DELETE FROM {TABLE_NAME}")
        )
    return result.rowcount
