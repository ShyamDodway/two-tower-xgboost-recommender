
import numpy as np
import pandas as pd
import faiss
from pathlib import Path


# File paths
DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")

TRAIN_PATH = DATA_DIR / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEST_PATH = DATA_DIR / "test.csv"

USER_EMBEDDINGS_PATH = ARTIFACT_DIR / "user_embeddings.npy"
INDEX_PATH = ARTIFACT_DIR / "movie_faiss.index"

K_VALUES = [5, 10, 20]


# Load data
train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)
test = pd.read_csv(TEST_PATH)

user_embeddings = np.load(USER_EMBEDDINGS_PATH)
index = faiss.read_index(str(INDEX_PATH))


# Find columns regardless of capitalization
def find_column(df, name):
    for column in df.columns:
        if column.lower() == name.lower():
            return column
    raise ValueError(f"Column '{name}' not found. Available: {list(df.columns)}")


user_col = find_column(train, "user_idx")
movie_col = find_column(train, "movie_idx")
rating_col = find_column(test, "Rating")

# Use training + validation history to filter seen movies
history = pd.concat([train, validation], ignore_index=True)

seen_movies = (
    history.groupby(user_col)[movie_col]
    .apply(set)
    .to_dict()
)

# Only ratings >= 4 are treated as relevant
relevant_test = test[test[rating_col] >= 4]

hits = {k: 0 for k in K_VALUES}
ndcg_sum = {k: 0.0 for k in K_VALUES}

evaluated_users = 0

print("Starting recommendation evaluation...")

for _, row in relevant_test.iterrows():

    user_id = int(row[user_col])
    target_movie = int(row[movie_col])

    # Get user's embedding
    query = user_embeddings[user_id].reshape(1, -1)

    # Search all movies, then filter watched movies
    scores, movie_ids = index.search(query, index.ntotal)

    watched = seen_movies.get(user_id, set())

    recommendations = [
        int(movie_id)
        for movie_id in movie_ids[0]
        if int(movie_id) not in watched
    ][:max(K_VALUES)]

    evaluated_users += 1

    # Find the rank of the relevant test movie
    if target_movie in recommendations:
        rank = recommendations.index(target_movie) + 1

        for k in K_VALUES:
            if rank <= k:
                hits[k] += 1
                ndcg_sum[k] += 1 / np.log2(rank + 1)


# Calculate final metrics
print("\n===== RECOMMENDATION EVALUATION =====")
print("Relevant test users evaluated:", evaluated_users)

if evaluated_users == 0:
    print("No relevant test users found. Check test ratings.")
else:
    for k in K_VALUES:
        recall = hits[k] / evaluated_users
        ndcg = ndcg_sum[k] / evaluated_users

        print(f"\nRecall@{k}: {recall:.4f}")
        print(f"NDCG@{k}:   {ndcg:.4f}")

print("\nEvaluation completed!")
