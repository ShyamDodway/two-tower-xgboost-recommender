
import torch
import numpy as np
from pathlib import Path

from two_tower import TwoTowerModel


ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "two_tower_model.pth"
GENRE_PATH = ARTIFACT_DIR / "movie_genre_features.npy"


# Load checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

num_users = checkpoint["num_users"]
num_movies = checkpoint["num_movies"]
embedding_dim = checkpoint["embedding_dim"]
num_genres = checkpoint["num_genres"]


# Load genre features
genre_features = torch.tensor(
    np.load(GENRE_PATH),
    dtype=torch.float32
)


# Recreate model
model = TwoTowerModel(
    num_users=num_users,
    num_movies=num_movies,
    embedding_dim=embedding_dim,
    num_genres=num_genres
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# Extract embeddings
with torch.no_grad():

    user_vectors = (
        model.user_embedding.weight.cpu().numpy().copy()
    )

    movie_id_vectors = (
        model.movie_embedding.weight.cpu().numpy().copy()
    )

    genre_vectors = (
        model.genre_projection(genre_features)
        .cpu()
        .numpy()
        .copy()
    )

    movie_bias = (
        model.movie_bias.weight.cpu().numpy().copy()
    )


# Combine movie ID and genre embeddings
movie_vectors = movie_id_vectors + genre_vectors


# Append 1 to user vectors
user_embeddings = np.concatenate(
    [
        user_vectors,
        np.ones((num_users, 1), dtype=np.float32)
    ],
    axis=1
)


# Append movie bias to movie vectors
movie_embeddings = np.concatenate(
    [
        movie_vectors,
        movie_bias
    ],
    axis=1
)


# Save embeddings
np.save(
    ARTIFACT_DIR / "user_embeddings.npy",
    user_embeddings
)

np.save(
    ARTIFACT_DIR / "movie_embeddings.npy",
    movie_embeddings
)


print("===== GENRE + BIAS-ENHANCED EMBEDDINGS =====")

print("User embeddings shape:", user_embeddings.shape)
print("Movie embeddings shape:", movie_embeddings.shape)

print("Number of genres:", num_genres)

print(
    "User embedding norm:",
    np.linalg.norm(user_embeddings[0])
)

print(
    "Movie embedding norm:",
    np.linalg.norm(movie_embeddings[0])
)

print("\nGenre-enhanced embeddings extracted successfully!")
