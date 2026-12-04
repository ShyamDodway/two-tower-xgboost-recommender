
import faiss
import numpy as np
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from xgboost import XGBRanker


# =====================================
# 1. PATHS
# =====================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
ARTIFACT_DIR = ROOT_DIR / "artifacts"


# =====================================
# 2. CREATE FASTAPI APP
# =====================================

app = FastAPI(
    title="Two-Stage Movie Recommendation API",
    description="Two-Tower + FAISS + XGBoost movie recommender",
    version="1.0.0"
)


# =====================================
# 3. LOAD MODEL AND DATA
# =====================================

print("Loading recommendation system...")

movies = pd.read_csv(
    DATA_DIR / "movies_processed.csv"
)

ratings = pd.read_csv(
    DATA_DIR / "ratings_processed.csv"
)

users = pd.read_csv(
    DATA_DIR / "users_processed.csv"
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

print("Models loaded successfully!")


# =====================================
# 4. POPULARITY FEATURES
# =====================================

train = pd.read_csv(
    DATA_DIR / "train.csv"
)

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


# =====================================
# 5. MAPPINGS AND FEATURES
# =====================================

movie_mapping = (
    movies.dropna(subset=["movie_idx"])
    .set_index("movie_idx")["MovieID"]
)

movie_mapping.index = movie_mapping.index.astype(int)

movie_lookup = (
    movies.dropna(subset=["movie_idx"])
    .set_index("movie_idx")
)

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


# User history
seen_movies = (
    ratings.groupby("user_idx")["movie_idx"]
    .apply(lambda values: set(values.astype(int)))
    .to_dict()
)


# =====================================
# 6. RECOMMENDATION ENDPOINT
# =====================================

@app.get("/recommend/{user_id}")

def recommend_movies(user_id: int, top_k: int = 10):

    # Validate user ID
    if user_id < 0 or user_id >= len(user_embeddings):
        raise HTTPException(
            status_code=404,
            detail="User ID not found"
        )

    if top_k < 1 or top_k > 100:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 100"
        )

    # Get user embedding
    query = np.ascontiguousarray(
        user_embeddings[user_id]
        .reshape(1, -1)
        .astype("float32")
    )

    # Retrieve candidates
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

        if len(candidates) == 500:
            break

    if not candidates:
        return {
            "user_id": user_id,
            "recommendations": []
        }

    candidate_ids = [
        movie_idx for movie_idx, score in candidates
    ]

    candidate_scores = [
        score for movie_idx, score in candidates
    ]

    # Get movie popularity features
    candidate_movie_ids = (
        movie_mapping.loc[candidate_ids].to_numpy()
    )

    candidate_stats = (
        movie_stats
        .reindex(candidate_movie_ids)
        .fillna(0)
        .reset_index(drop=True)
    )

    # Get genre features
    candidate_genres = pd.DataFrame(
        genre_features[candidate_ids],
        columns=genre_columns
    )

    # Build ranking features
    candidate_data = pd.DataFrame({

        "similarity_score": candidate_scores,

        "rating_count": candidate_stats["rating_count"],

        "average_rating": candidate_stats["average_rating"],

        "popularity_score": candidate_stats["popularity_score"]

    })

    candidate_data = pd.concat(
        [candidate_data, candidate_genres],
        axis=1
    )

    X = candidate_data[feature_columns]

    # XGBoost prediction
    predictions = ranker.predict(X)

    sorted_positions = np.argsort(
        -predictions
    )[:top_k]

    # Prepare response
    recommendations = []

    for position in sorted_positions:

        movie_idx = candidate_ids[position]

        movie_id = int(
            movie_mapping.loc[movie_idx]
        )

        movie = movie_lookup.loc[movie_idx]

        recommendations.append({

            "movie_id": movie_id,

            "title": movie["Title"],

            "genres": movie["Genres"],

            "ranking_score": round(
                float(predictions[position]), 4
            )

        })

    return {
        "user_id": user_id,
        "recommendations": recommendations
    }


# =====================================
# 7. ROOT ENDPOINT
# =====================================

@app.get("/")
def home():

    return {
        "message": "Two-Stage Movie Recommendation API",
        "status": "running",
        "model": "Two-Tower + FAISS + XGBoost"
    }
