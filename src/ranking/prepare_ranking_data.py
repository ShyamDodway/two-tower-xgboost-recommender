
import faiss
import numpy as np
import pandas as pd

from pathlib import Path


# Paths
DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")

OUTPUT_PATH = DATA_DIR / "ranking_train.csv"

# Configuration
TOP_CANDIDATES = 500


print("Loading project data...")


# Load datasets
train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")

movies = pd.read_csv(
    DATA_DIR / "movies_processed.csv"
)

user_embeddings = np.load(
    ARTIFACT_DIR / "user_embeddings.npy"
)

genre_features = np.load(
    ARTIFACT_DIR / "movie_genre_features.npy"
)

with open(
    ARTIFACT_DIR / "genre_names.txt",
    encoding="utf-8"
) as file:
    genre_names = file.read().splitlines()

index = faiss.read_index(
    str(ARTIFACT_DIR / "movie_faiss.index")
)


# Calculate popularity features using training data only
movie_stats = (
    train.groupby("MovieID")
    .agg(
        rating_count=("Rating", "count"),
        average_rating=("Rating", "mean")
    )
    .reset_index()
)

C = movie_stats["average_rating"].mean()
m = movie_stats["rating_count"].quantile(0.75)

movie_stats["popularity_score"] = (
    (
        movie_stats["rating_count"]
        / (movie_stats["rating_count"] + m)
    ) * movie_stats["average_rating"]
    +
    (
        m
        / (movie_stats["rating_count"] + m)
    ) * C
)


# Map movie_idx to MovieID
movie_mapping = movies[
    ["movie_idx", "MovieID"]
].dropna().copy()

movie_mapping["movie_idx"] = (
    movie_mapping["movie_idx"].astype(int)
)

movie_mapping["MovieID"] = (
    movie_mapping["MovieID"].astype(int)
)


# Prepare validation labels
validation["label"] = (
    validation["Rating"] >= 4
).astype(int)

validation_targets = {
    int(row.user_idx): (
        int(row.movie_idx),
        int(row.label)
    )
    for row in validation.itertuples()
}


# Training history: only training interactions
seen_movies = (
    train.groupby("user_idx")["movie_idx"]
    .apply(lambda values: set(values.astype(int)))
    .to_dict()
)


# Generate candidates
candidate_records = []

positive_users = 0

print("\nGenerating FAISS candidates...")


for user_id in range(len(user_embeddings)):

    query = np.ascontiguousarray(
        user_embeddings[user_id]
        .reshape(1, -1)
        .astype("float32")
    )

    scores, movie_ids = index.search(
        query,
        index.ntotal
    )

    watched = seen_movies.get(user_id, set())

    candidates = []

    for movie_idx, score in zip(
        movie_ids[0],
        scores[0]
    ):

        movie_idx = int(movie_idx)

        if movie_idx == -1:
            continue

        if movie_idx in watched:
            continue

        candidates.append(
            (movie_idx, float(score))
        )

        if len(candidates) == TOP_CANDIDATES:
            break

    # Skip users without a relevant validation target
    target = validation_targets.get(user_id)

    if target is None:
        continue

    target_movie, target_label = target

    # Keep only users with a positive candidate
    has_positive = (
        target_label == 1
        and any(
            movie_idx == target_movie
            for movie_idx, _ in candidates
        )
    )

    if not has_positive:
        continue

    positive_users += 1

    for movie_idx, score in candidates:

        label = int(
            movie_idx == target_movie
            and target_label == 1
        )

        candidate_records.append({
            "user_idx": user_id,
            "movie_idx": movie_idx,
            "similarity_score": score,
            "label": label
        })


# Convert to DataFrame
ranking_data = pd.DataFrame(candidate_records)


if ranking_data.empty:
    raise ValueError(
        "No positive ranking candidates found. "
        "Check FAISS retrieval and validation data."
    )


# Add MovieID
ranking_data = ranking_data.merge(
    movie_mapping,
    on="movie_idx",
    how="left"
)


# Add popularity features
ranking_data = ranking_data.merge(
    movie_stats,
    on="MovieID",
    how="left"
)

ranking_data[
    ["rating_count", "average_rating", "popularity_score"]
] = ranking_data[
    ["rating_count", "average_rating", "popularity_score"]
].fillna(0)


# Add genre features
genre_columns = [
    f"genre_{name}"
    for name in genre_names
]

genre_df = pd.DataFrame(
    genre_features,
    columns=genre_columns
)

genre_df["movie_idx"] = np.arange(
    len(genre_df)
)

ranking_data = ranking_data.merge(
    genre_df,
    on="movie_idx",
    how="left"
)


# Save ranking dataset
ranking_data.to_csv(
    OUTPUT_PATH,
    index=False
)


# Results
print("\n===== RANKING DATASET RESULTS =====")

print("Total candidate rows:", len(ranking_data))
print("Users with positive candidates:", positive_users)

print(
    "Positive examples:",
    int(ranking_data["label"].sum())
)

print(
    "Negative examples:",
    int((ranking_data["label"] == 0).sum())
)

print(
    "Feature columns:",
    len(ranking_data.columns)
)

print("\nSaved to:", OUTPUT_PATH)

print("\nRanking dataset preparation completed!")
