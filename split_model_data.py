
import pandas as pd

# Load the modelling dataset
df = pd.read_csv(
    "data/model_dataset.csv",
    parse_dates=["order_timestamp_clean"]
)

# Define the chronological cutoff
cutoff = df["order_timestamp_clean"].quantile(0.80)

# Split chronologically
train_df = df[df["order_timestamp_clean"] <= cutoff].copy()
test_df = df[df["order_timestamp_clean"] > cutoff].copy()

# Separate target from predictors
X_train = train_df.drop(
    columns=["order_timestamp_clean", "returned"]
)

y_train = train_df["returned"]

X_test = test_df.drop(
    columns=["order_timestamp_clean", "returned"]
)

y_test = test_df["returned"]

# Save the split datasets
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)
y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

print("\n========== TRAINING AND TESTING SPLIT ==========")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nChronological cutoff:", cutoff)

print("\nTraining period:")
print(train_df["order_timestamp_clean"].min())
print(train_df["order_timestamp_clean"].max())

print("\nTesting period:")
print(test_df["order_timestamp_clean"].min())
print(test_df["order_timestamp_clean"].max())
