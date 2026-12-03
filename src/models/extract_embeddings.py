
import torch
import numpy as np
from pathlib import Path

from two_tower import TwoTowerModel


# Paths
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACT_DIR / "two_tower_model.pth"

# Load trained model checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

# Model configuration
num_users = checkpoint["num_users"]
num_movies = checkpoint["num_movies"]
embedding_dim = checkpoint["embedding_dim"]

# Recreate model
model = TwoTowerModel(
    num_users=num_users,
    num_movies=num_movies,
    embedding_dim=embedding_dim
)

# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

# Evaluation mode
model.eval()

# Extract embeddings
with torch.no_grad():

    user_embeddings = (
        model.user_embedding.weight.cpu().numpy()
    )

    movie_embeddings = (
        model.movie_embedding.weight.cpu().numpy()
    )

# Normalize embeddings for cosine similarity
user_norms = np.linalg.norm(
    user_embeddings,
    axis=1,
    keepdims=True
)

movie_norms = np.linalg.norm(
    movie_embeddings,
    axis=1,
    keepdims=True
)

user_embeddings = user_embeddings / np.maximum(
    user_norms, 1e-12
)

movie_embeddings = movie_embeddings / np.maximum(
    movie_norms, 1e-12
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

# Display results
print("===== EMBEDDING RESULTS =====")

print("User embeddings shape:", user_embeddings.shape)
print("Movie embeddings shape:", movie_embeddings.shape)

print("\nUser embedding sample:")
print(user_embeddings[0][:5])

print("\nMovie embedding sample:")
print(movie_embeddings[0][:5])

print("\nEmbeddings extracted successfully!")
