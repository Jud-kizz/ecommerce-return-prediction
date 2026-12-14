
import pandas as pd
import joblib

# Load the trained Random Forest pipeline
model = joblib.load("models/random_forest_model.pkl")

# Extract fitted preprocessing and classifier
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Get the names of transformed features
feature_names = preprocessor.get_feature_names_out()

# Extract Random Forest feature importance
importance_values = classifier.feature_importances_

# Create feature importance table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 20 FEATURE IMPORTANCES ==========")
print(importance_df.head(20).to_string(index=False))

# Save detailed results
importance_df.to_csv(
    "outputs/random_forest_feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully.")


# Aggregate importance using the actual transformer prefixes

def get_original_feature(feature_name):

    if feature_name.startswith("numeric__"):
        return feature_name.replace("numeric__", "")

    if feature_name.startswith("categorical__"):
        category_feature = feature_name.replace(
            "categorical__", ""
        )

        original_features = [
            "payment_method",
            "currency",
            "product_category",
            "supplier_tier",
            "customer_region",
            "acquisition_channel"
        ]

        for original in original_features:
            if category_feature.startswith(original + "_"):
                return original

    return feature_name


importance_df["Original_Feature"] = (
    importance_df["Feature"].apply(get_original_feature)
)

grouped_importance = (
    importance_df
    .groupby("Original_Feature")["Importance"]
    .sum()
    .sort_values(ascending=False)
)

print("\n========== VERIFIED FEATURE IMPORTANCE ==========")
print(grouped_importance.to_string())

print(
    "\nTotal importance:",
    round(grouped_importance.sum(), 6)
)
