
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/processed")

# Load datasets
train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

popularity = pd.read_csv(
    DATA_DIR / "popularity_baseline.csv"
)

movies = pd.read_csv(
    DATA_DIR / "movies_processed.csv"
)

# Map original MovieID to zero-based movie_idx
movie_mapping = movies.dropna(
    subset=["movie_idx"]
).copy()

movie_mapping["movie_idx"] = (
    movie_mapping["movie_idx"].astype(int)
)

popularity = popularity.merge(
    movie_mapping[["MovieID", "movie_idx"]],
    on="MovieID",
    how="inner"
)

# Sort movies by popularity
popularity = popularity.sort_values(
    "popularity_score",
    ascending=False
)

# Build seen-movie history
history = pd.concat(
    [train, validation],
    ignore_index=True
)

seen_movies = (
    history.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

# Relevant test interactions
relevant_test = test[
    test["Rating"] >= 4
]

K_VALUES = [5, 10, 20]

hits = {k: 0 for k in K_VALUES}
ndcg_sum = {k: 0.0 for k in K_VALUES}

evaluated_users = 0

print("Starting popularity baseline evaluation...")

for _, row in relevant_test.iterrows():

    user_id = int(row["user_idx"])
    target_movie = int(row["movie_idx"])

    watched = seen_movies.get(user_id, set())

    # Remove movies already watched by the user
    recommendations = [
        int(movie_id)
        for movie_id in popularity["movie_idx"]
        if int(movie_id) not in watched
    ][:max(K_VALUES)]

    evaluated_users += 1

    if target_movie in recommendations:

        rank = recommendations.index(target_movie) + 1

        for k in K_VALUES:

            if rank <= k:

                hits[k] += 1

                ndcg_sum[k] += (
                    1 / np.log2(rank + 1)
                )


# Display results
print("\n===== POPULARITY BASELINE RESULTS =====")
print("Relevant test users evaluated:", evaluated_users)

for k in K_VALUES:

    recall = hits[k] / evaluated_users
    ndcg = ndcg_sum[k] / evaluated_users

    print(f"\nRecall@{k}: {recall:.4f}")
    print(f"NDCG@{k}:   {ndcg:.4f}")

print("\nPopularity evaluation completed!")
