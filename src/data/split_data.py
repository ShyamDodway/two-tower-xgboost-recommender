
import pandas as pd
from pathlib import Path

# File locations
PROCESSED_DIR = Path("data/processed")

# Load preprocessed ratings
ratings = pd.read_csv(
    PROCESSED_DIR / "ratings_processed.csv"
)

print("Original dataset shape:", ratings.shape)

# Sort each user's interactions chronologically.
# MovieID provides a deterministic tie-breaker
# when two ratings have the same timestamp.
ratings = ratings.sort_values(
    ["user_idx", "Timestamp", "MovieID"],
    kind="mergesort"
).reset_index(drop=True)

# Count interactions from the latest backwards for each user
ratings["latest_rank"] = (
    ratings.groupby("user_idx").cumcount(ascending=False)
)

# Latest interaction = test
test_data = ratings[
    ratings["latest_rank"] == 0
].copy()

# Second-latest interaction = validation
validation_data = ratings[
    ratings["latest_rank"] == 1
].copy()

# All older interactions = training
train_data = ratings[
    ratings["latest_rank"] >= 2
].copy()

# Remove temporary column
for dataset in [train_data, validation_data, test_data]:
    dataset.drop(columns=["latest_rank"], inplace=True)

# Save the three datasets
train_data.to_csv(
    PROCESSED_DIR / "train.csv",
    index=False
)

validation_data.to_csv(
    PROCESSED_DIR / "validation.csv",
    index=False
)

test_data.to_csv(
    PROCESSED_DIR / "test.csv",
    index=False
)

# Display split information
print("\n===== SPLIT RESULTS =====")

print("Training records:", len(train_data))
print("Validation records:", len(validation_data))
print("Testing records:", len(test_data))

print("\n===== USER COUNTS =====")

print("Training users:", train_data["user_idx"].nunique())
print("Validation users:", validation_data["user_idx"].nunique())
print("Testing users:", test_data["user_idx"].nunique())

print("\n===== FINAL CHECK =====")

print(
    "Total records:",
    len(train_data) + len(validation_data) + len(test_data)
)

print("\nChronological splitting completed!")
