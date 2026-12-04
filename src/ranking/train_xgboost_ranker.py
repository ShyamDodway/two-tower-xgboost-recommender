
import pandas as pd
import joblib

from pathlib import Path
from xgboost import XGBRanker


# Paths
DATA_PATH = Path("data/processed/ranking_train.csv")
MODEL_PATH = Path("artifacts/xgboost_ranker.json")

print("Loading ranking dataset...")

df = pd.read_csv(DATA_PATH)

# Sort users so each ranking group is consecutive
df = df.sort_values("user_idx").reset_index(drop=True)

# Select model features
genre_columns = [
    col for col in df.columns
    if col.startswith("genre_")
]

feature_columns = [
    "similarity_score",
    "rating_count",
    "average_rating",
    "popularity_score"
] + genre_columns

X = df[feature_columns]
y = df["label"]

# Group sizes for learning-to-rank
group = (
    df.groupby("user_idx", sort=True)
    .size()
    .to_numpy()
)

print("Training rows:", len(X))
print("Number of user groups:", len(group))
print("Features:", len(feature_columns))

# Create ranker
ranker = XGBRanker(
    objective="rank:pairwise",
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    n_jobs=2,
    random_state=42,
    eval_metric="ndcg@10"
)

print("\nTraining XGBoost Ranker...")

ranker.fit(
    X,
    y,
    group=group,
    verbose=True
)

# Save model
MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

ranker.save_model(str(MODEL_PATH))

print("\n===== XGBOOST TRAINING RESULTS =====")
print("Training completed!")
print("Model saved at:", MODEL_PATH)
print("Features used:", len(feature_columns))
