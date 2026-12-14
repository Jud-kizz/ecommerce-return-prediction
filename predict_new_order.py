
import joblib
import pandas as pd

# 1. Load the saved Random Forest model
model = joblib.load("models/random_forest_model.pkl")

print("Random Forest model loaded successfully!")

# 2. Collect details for a new order
new_order = {
    "quantity": 1,
    "discount_pct": 0.10,
    "unit_price_usd": 45.00,
    "weight_kg": 1.50,
    "payment_method": "Mobile Money",
    "currency": "NGN",
    "product_category": "Fashion & Apparel",
    "supplier_tier": "Tier_1_Verified",
    "customer_region": "West Africa",
    "acquisition_channel": "Instagram/TikTok"
}

# 3. Convert the order into a DataFrame
new_order_df = pd.DataFrame([new_order])

# 4. Generate prediction and probability
prediction = model.predict(new_order_df)[0]
probability = model.predict_proba(new_order_df)[0][1]

# 5. Display the result
print("\nNEW ORDER PREDICTION")
print("--------------------")

if prediction == 1:
    print("Predicted outcome: Returned")
else:
    print("Predicted outcome: Completed")

print(f"Estimated return probability: {probability:.2%}")
