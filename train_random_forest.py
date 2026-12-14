
import pandas as pd
import joblib
import time

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score
)

print("Loading datasets...")

X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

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

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", numerical_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

random_forest = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=50,
            class_weight="balanced",
            max_features="sqrt",
            n_jobs=-1,
            random_state=42
        ))
    ]
)

print("\nTraining Random Forest...")

start_time = time.time()
random_forest.fit(X_train, y_train)
end_time = time.time()

print("Training completed.")
print(f"Training time: {(end_time - start_time) / 60:.2f} minutes")

print("\nGenerating predictions...")

y_pred = random_forest.predict(X_test)
y_probability = random_forest.predict_proba(X_test)[:, 1]

print("\n========== RANDOM FOREST PERFORMANCE ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Completed", "Returned"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC Score:")
print(round(roc_auc_score(y_test, y_probability), 4))

joblib.dump(
    random_forest,
    "models/random_forest_model.pkl"
)

print("\nRandom Forest model saved successfully.")
