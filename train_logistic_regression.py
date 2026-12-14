
import pandas as pd
import joblib
import time

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score
)

# --------------------------------------------------
# 1. LOAD TRAINING AND TESTING DATA
# --------------------------------------------------

print("Loading datasets...")

X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# --------------------------------------------------
# 2. IDENTIFY FEATURE TYPES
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


# --------------------------------------------------
# 3. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numerical_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)


# --------------------------------------------------
# 4. BUILD LOGISTIC REGRESSION MODEL
# --------------------------------------------------

logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs"
        ))
    ]
)


# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

print("\nTraining Logistic Regression model...")

start_time = time.time()

logistic_model.fit(X_train, y_train)

end_time = time.time()

print("Training completed.")
print(f"Training time: {(end_time - start_time) / 60:.2f} minutes")


# --------------------------------------------------
# 6. MAKE TEST PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = logistic_model.predict(X_test)

y_probability = logistic_model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 7. EVALUATE MODEL
# --------------------------------------------------

print("\n========== MODEL PERFORMANCE ==========")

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


# --------------------------------------------------
# 8. SAVE MODEL
# --------------------------------------------------

joblib.dump(
    logistic_model,
    "models/logistic_regression_model.pkl"
)

print("\nModel saved successfully.")
