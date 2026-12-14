
import pandas as pd
from sqlalchemy import text
from database import create_db_engine

# Connect to PostgreSQL
engine = create_db_engine()

# Extract eligible order records
query = text("""
    SELECT
        order_id,
        order_timestamp_clean,
        order_status,
        quantity,
        discount_pct,
        payment_method,
        currency,
        COALESCE(
            NULLIF(TRIM(customer_region), ''),
            'Unknown Region'
        ) AS customer_region,
        COALESCE(
            NULLIF(TRIM(product_category), ''),
            'Unknown Category'
        ) AS product_category,
        COALESCE(
            NULLIF(TRIM(supplier_tier), ''),
            'Unknown Supplier Tier'
        ) AS supplier_tier,
        COALESCE(
            NULLIF(TRIM(acquisition_chanel), ''),
            'Unknown Channel'
        ) AS acquisition_channel,
        unit_price_usd,
        weight_kg

    FROM public.ecommerce_final_analysis

    WHERE order_status IN ('Completed', 'Returned')
      AND invalid_quantity_flag = FALSE
      AND duplicate_order_id_flag = FALSE

    ORDER BY order_timestamp_clean;
""")

print("\nExtracting modelling dataset...")

with engine.connect() as connection:
    df = pd.read_sql(query, connection)

engine.dispose()

print("\nDataset successfully extracted!")
print("Number of records:", f"{len(df):,}")
print("Number of columns:", len(df.columns))

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

# Save a working copy locally
df.to_csv(
    "data/returns_modelling_dataset.csv",
    index=False
)

print("\nDataset saved successfully!")
