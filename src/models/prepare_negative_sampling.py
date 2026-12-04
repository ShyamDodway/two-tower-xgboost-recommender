
import pandas as pd
import numpy as np
from pathlib import Path

# Paths
DATA_DIR = Path("data/processed")

TRAIN_PATH = DATA_DIR / "train.csv"
ALL_RATINGS_PATH = DATA_DIR / "ratings_processed.csv"

OUTPUT_PATH = DATA_DIR / "two_tower_training.csv"

# Reproducibility
rng = np.random.default_rng(42)

# Load data
train = pd.read_csv(TRAIN_PATH)
all_ratings = pd.read_csv(ALL_RATINGS_PATH)

num_users = 6040
num_movies = 3706

all_movie_ids = np.arange(num_movies)

# Separate positive and explicit negative interactions
positive = train.loc[
    train["Rating"] >= 4,
    ["user_idx", "movie_idx"]
].copy()

positive["label"] = 1

explicit_negative = train.loc[
    train["Rating"] < 4,
    ["user_idx", "movie_idx"]
].copy()

explicit_negative["label"] = 0

print("Positive interactions:", len(positive))
print("Explicit negative interactions:", len(explicit_negative))

# Build each user's complete watched-movie set
seen_by_user = (
    all_ratings.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

# Sample unseen movies
sampled_users = []
sampled_movies = []

for user_id, user_positive in positive.groupby("user_idx"):

    watched = seen_by_user.get(user_id, set())

    candidates = np.setdiff1d(
        all_movie_ids,
        np.fromiter(watched, dtype=np.int64)
    )

    if len(candidates) == 0:
        continue

    sample_count = len(user_positive)

    sampled = rng.choice(
        candidates,
        size=sample_count,
        replace=(len(candidates) < sample_count)
    )

    sampled_users.extend([user_id] * len(sampled))
    sampled_movies.extend(sampled)

# Create sampled negative dataset
sampled_negative = pd.DataFrame({
    "user_idx": sampled_users,
    "movie_idx": sampled_movies,
    "label": 0
})

# Combine all training examples
training_data = pd.concat(
    [positive, explicit_negative, sampled_negative],
    ignore_index=True
)

# Shuffle examples
training_data = training_data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save new dataset
training_data.to_csv(OUTPUT_PATH, index=False)

# Results
print("\n===== NEGATIVE SAMPLING RESULTS =====")
print("Positive examples:", len(positive))
print("Explicit negatives:", len(explicit_negative))
print("Sampled unseen negatives:", len(sampled_negative))
print("Total training examples:", len(training_data))

print("\nLabel distribution:")
print(training_data["label"].value_counts().sort_index())

print("\nSaved to:", OUTPUT_PATH)
print("\nNegative sampling completed!")
