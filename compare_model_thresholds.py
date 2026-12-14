
import pandas as pd
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

# Load test data and models
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").squeeze()

logistic_model = joblib.load(
    "models/logistic_regression_model.pkl"
)

random_forest = joblib.load(
    "models/random_forest_model.pkl"
)

# Get predicted probabilities
logistic_prob = logistic_model.predict_proba(X_test)[:, 1]
forest_prob = random_forest.predict_proba(X_test)[:, 1]

thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]

results = []

for model_name, probabilities in [
    ("Logistic Regression", logistic_prob),
    ("Random Forest", forest_prob)
]:
    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            )
        })

results_df = pd.DataFrame(results)

print("\n========== THRESHOLD COMPARISON ==========")

print(
    results_df.round(4).to_string(index=False)
)

results_df.to_csv(
    "outputs/threshold_comparison.csv",
    index=False
)

print("\nResults saved to outputs/threshold_comparison.csv")
