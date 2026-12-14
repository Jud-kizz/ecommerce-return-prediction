
import pandas as pd
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# --------------------------------------------------
# 1. LOAD TRAINING AND TESTING DATA
# --------------------------------------------------

X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

print("Data loaded successfully!")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# --------------------------------------------------
# 2. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------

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

print("\nNumerical features:", numerical_features)
print("Categorical features:", categorical_features)

print(
    "\nFeature count:",
    len(numerical_features) + len(categorical_features)
)


# --------------------------------------------------
# 3. DEFINE THE THREE FEATURE CONFIGURATIONS
# --------------------------------------------------

experiments = {
    "Model A - All Features": {
        "numerical": numerical_features,
        "categorical": categorical_features
    },

    "Model B - Without Payment Method": {
        "numerical": numerical_features,
        "categorical": [
            feature for feature in categorical_features
            if feature != "payment_method"
        ]
    },

    "Model C - Without Payment Method and Product Category": {
        "numerical": numerical_features,
        "categorical": [
            feature for feature in categorical_features
            if feature not in ["payment_method", "product_category"]
        ]
    }
}


# --------------------------------------------------
# 4. DISPLAY FEATURES IN EACH EXPERIMENT
# --------------------------------------------------

for model_name, features in experiments.items():

    selected_features = (
        features["numerical"] + features["categorical"]
    )

    print(f"\n{model_name}")
    print("Number of features:", len(selected_features))
    print("Features:", selected_features)


# --------------------------------------------------
# 5. DEFINE THE MODEL TRAINING FUNCTION
# --------------------------------------------------

def build_model(numerical, categorical):

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numerical),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical
            )
        ]
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=50,
        class_weight="balanced",
        max_features="sqrt",
        n_jobs=-1,
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    return pipeline


# --------------------------------------------------
# 6. TRAIN AND EVALUATE EACH EXPERIMENT
# --------------------------------------------------

results = []

for model_name, features in experiments.items():

    print("\n" + "=" * 60)
    print(f"TRAINING: {model_name}")
    print("=" * 60)

    selected_features = (
        features["numerical"] + features["categorical"]
    )

    # Select relevant columns
    X_train_subset = X_train[selected_features]
    X_test_subset = X_test[selected_features]

    # Build the model
    pipeline = build_model(
        features["numerical"],
        features["categorical"]
    )

    # Train the model
    start_time = time.time()

    pipeline.fit(X_train_subset, y_train)

    training_time = (time.time() - start_time) / 60

    print(f"Training completed in {training_time:.2f} minutes.")

    # Generate predictions
    y_pred = pipeline.predict(X_test_subset)
    y_prob = pipeline.predict_proba(X_test_subset)[:, 1]

    # Evaluate performance
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_prob)

    # Store results
    results.append({
        "Model": model_name,
        "Features": len(selected_features),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "Training_Time_Minutes": training_time
    })

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")


# --------------------------------------------------
# 7. COMPARE ALL THREE MODELS AND EXPORT RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC_AUC",
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "outputs/feature_ablation_results.csv",
    index=False
)

print("\nFeature ablation results saved successfully!")
