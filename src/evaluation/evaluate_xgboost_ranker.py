
import faiss
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBRanker


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")

TOP_CANDIDATES = 500
K_VALUES = [5, 10, 20]

print("Loading evaluation data...")


# ==========================================
# 2. LOAD DATA
# ==========================================

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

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

ranker = XGBRanker()

ranker.load_model(
    str(ARTIFACT_DIR / "xgboost_ranker.json")
)


# ==========================================
# 3. FEATURE COLUMNS
# ==========================================

genre_columns = [
    f"genre_{name}"
    for name in genre_names
]

feature_columns = [
    "similarity_score",
    "rating_count",
    "average_rating",
    "popularity_score"
] + genre_columns


# ==========================================
# 4. POPULARITY FEATURES
# ==========================================

# Use training data only to avoid leakage.

movie_stats = (
    train.groupby("MovieID")
    .agg(
        rating_count=("Rating", "count"),
        average_rating=("Rating", "mean")
    )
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


# ==========================================
# 5. MOVIE MAPPING
# ==========================================

movie_mapping = (
    movies.dropna(subset=["movie_idx"])
    .set_index("movie_idx")["MovieID"]
)

movie_mapping.index = movie_mapping.index.astype(int)


# ==========================================
# 6. USER WATCH HISTORY
# ==========================================

# Test recommendations must exclude
# movies watched in train and validation.

history = pd.concat(
    [train, validation],
    ignore_index=True
)

seen_movies = (
    history.groupby("user_idx")["movie_idx"]
    .apply(lambda values: set(values.astype(int)))
    .to_dict()
)


# ==========================================
# 7. TEST TARGETS
# ==========================================

test["label"] = (
    test["Rating"] >= 4
).astype(int)

relevant_test = test[
    test["label"] == 1
]

test_targets = {
    int(row.user_idx): int(row.movie_idx)
    for row in relevant_test.itertuples()
}

total_relevant_users = len(test_targets)

print(
    "Relevant test users:",
    total_relevant_users
)


# ==========================================
# 8. POPULARITY BASELINE
# ==========================================

popularity_table = (
    movie_mapping.rename("MovieID")
    .to_frame()
    .join(movie_stats, on="MovieID")
)

popularity_table["popularity_score"] = (
    popularity_table["popularity_score"].fillna(0)
)

popularity_order = (
    popularity_table.sort_values(
        "popularity_score",
        ascending=False
    ).index.to_numpy()
)


# ==========================================
# 9. METRIC CALCULATION
# ==========================================

def calculate_metrics(rankings, targets):

    results = {}

    for k in K_VALUES:

        hits = 0
        ndcg_sum = 0

        for user_id, target_movie in targets.items():

            ranked_movies = rankings.get(
                user_id, []
            )

            if target_movie in ranked_movies[:k]:

                hits += 1

                rank = (
                    ranked_movies.index(target_movie) + 1
                )

                ndcg_sum += (
                    1 / np.log2(rank + 1)
                )

        results[f"Recall@{k}"] = (
            hits / total_relevant_users
        )

        results[f"NDCG@{k}"] = (
            ndcg_sum / total_relevant_users
        )

    return results


# ==========================================
# 10. GENERATE TEST RECOMMENDATIONS
# ==========================================

retrieval_rankings = {}
xgboost_rankings = {}
popularity_rankings = {}

retrieved_positive_count = 0

print("\nGenerating test recommendations...")

for user_id, target_movie in test_targets.items():

    # Get user embedding
    query = np.ascontiguousarray(
        user_embeddings[user_id]
        .reshape(1, -1)
        .astype("float32")
    )

    # Retrieve candidates from FAISS
    scores, movie_ids = index.search(
        query,
        index.ntotal
    )

    watched = seen_movies.get(
        user_id, set()
    )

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

    candidate_ids = [
        movie_idx
        for movie_idx, score in candidates
    ]

    candidate_scores = [
        score
        for movie_idx, score in candidates
    ]

    # --------------------------------------
    # Two-Tower ranking
    # --------------------------------------

    retrieval_rankings[user_id] = candidate_ids

    if target_movie in candidate_ids:
        retrieved_positive_count += 1

    # --------------------------------------
    # XGBoost ranking
    # --------------------------------------

    if not candidate_ids:

        xgboost_rankings[user_id] = []

    else:

        candidate_movie_ids = (
            movie_mapping.loc[candidate_ids]
            .to_numpy()
        )

        candidate_stats = (
            movie_stats
            .reindex(candidate_movie_ids)
            .fillna(0)
            .reset_index(drop=True)
        )

        candidate_genres = pd.DataFrame(
            genre_features[candidate_ids],
            columns=genre_columns
        )

        candidate_data = pd.DataFrame({

            "similarity_score": candidate_scores,

            "rating_count": (
                candidate_stats["rating_count"]
            ),

            "average_rating": (
                candidate_stats["average_rating"]
            ),

            "popularity_score": (
                candidate_stats["popularity_score"]
            )
        })

        candidate_data = pd.concat(
            [
                candidate_data,
                candidate_genres
            ],
            axis=1
        )

        X = candidate_data[feature_columns]

        predictions = ranker.predict(X)

        sorted_positions = np.argsort(
            -predictions
        )

        xgboost_rankings[user_id] = [
            candidate_ids[position]
            for position in sorted_positions
        ]

    # --------------------------------------
    # Popularity ranking
    # --------------------------------------

    popularity_rankings[user_id] = [
        int(movie_idx)
        for movie_idx in popularity_order
        if int(movie_idx) not in watched
    ][:TOP_CANDIDATES]


# ==========================================
# 11. EVALUATION
# ==========================================

candidate_recall = (
    retrieved_positive_count
    / total_relevant_users
)

retrieval_metrics = calculate_metrics(
    retrieval_rankings,
    test_targets
)

xgboost_metrics = calculate_metrics(
    xgboost_rankings,
    test_targets
)

popularity_metrics = calculate_metrics(
    popularity_rankings,
    test_targets
)


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\n===== TEST CANDIDATE COVERAGE =====")

print(
    "Retrieved positive movies:",
    f"{retrieved_positive_count}/{total_relevant_users}"
)

print(
    f"Candidate Recall@500: {candidate_recall:.4f}"
)

print("\n===== FINAL MODEL COMPARISON =====")

results = pd.DataFrame({

    "Two-Tower": retrieval_metrics,

    "Two-Tower + XGBoost": xgboost_metrics,

    "Popularity": popularity_metrics

})

print(
    results.round(4).to_string()
)

print("\nEvaluation completed!")
