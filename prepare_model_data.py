
import pandas as pd

# Load the prepared dataset
df = pd.read_csv("data/returns_modelling_dataset.csv")

# Define the selected features
numerical_features = [
    "quantity",
    "discount_pct",
    "unit_price_usd",
    "weight_kg"
]

categorical_features = [
    "payment_method",
    "currency",
    "product_category",
    "supplier_tier",
    "customer_region",
    "acquisition_channel"
]

# Create the binary target
df["returned"] = (df["order_status"] == "Returned").astype(int)

# Keep only the selected columns
selected_columns = (
    ["order_timestamp_clean", "returned"]
    + numerical_features
    + categorical_features
)

model_df = df[selected_columns].copy()

# Sort chronologically
model_df["order_timestamp_clean"] = pd.to_datetime(
    model_df["order_timestamp_clean"]
)

model_df = model_df.sort_values(
    "order_timestamp_clean"
).reset_index(drop=True)

# Save the modelling dataset
model_df.to_csv(
    "data/model_dataset.csv",
    index=False
)

print("\n========== MODEL DATASET SUMMARY ==========")
print("Rows:", f"{len(model_df):,}")
print("Columns:", len(model_df.columns))

print("\nTarget distribution:")
print(model_df["returned"].value_counts())

print("\nTarget percentage:")
print(
    (model_df["returned"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nMissing values:")
print(model_df.isnull().sum())

print("\nFirst five rows:")
print(model_df.head())
