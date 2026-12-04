
import faiss
import numpy as np
import pandas as pd
from pathlib import Path

ARTIFACT_DIR = Path("artifacts")
DATA_DIR = Path("data/processed")

# Load user embeddings
user_embeddings = np.load(
    ARTIFACT_DIR / "user_embeddings.npy"
)

# Load FAISS index
index = faiss.read_index(
    str(ARTIFACT_DIR / "movie_faiss.index")
)

# Load movie information
movies = pd.read_csv(
    DATA_DIR / "movies_processed.csv"
)

# Load training history
train = pd.read_csv(
    DATA_DIR / "train.csv"
)

# Select user
user_id = 0

# Find movies already watched by this user in training data
watched_movies = set(
    train.loc[
        train["user_idx"] == user_id,
        "movie_idx"
    ].tolist()
)

# Get user embedding
user_vector = user_embeddings[user_id]

query_vector = np.ascontiguousarray(
    user_vector.reshape(1, -1).astype("float32")
)

# Search all movies
scores, movie_indices = index.search(
    query_vector,
    index.ntotal
)

# Filter out already watched movies
recommendations = []

for movie_idx, score in zip(
    movie_indices[0],
    scores[0]
):
    if movie_idx == -1:
        continue

    if movie_idx not in watched_movies:
        recommendations.append({
            "movie_idx": int(movie_idx),
            "similarity_score": float(score)
        })

    if len(recommendations) == 10:
        break

# Convert recommendations into DataFrame
recommendations = pd.DataFrame(recommendations)

# Add movie titles
recommendations = recommendations.merge(
    movies[["movie_idx", "MovieID", "Title"]],
    on="movie_idx",
    how="left"
)

print(f"\n===== UPDATED TOP 10 MOVIES FOR USER {user_id} =====")

print(
    recommendations[
        ["Title", "MovieID", "similarity_score"]
    ].to_string(index=False)
)

print("\nMovies already watched:", len(watched_movies))
print("Recommendations generated:", len(recommendations))

print("\nRecommendation retrieval completed!")
