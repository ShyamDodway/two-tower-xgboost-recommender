
import torch

from two_tower import TwoTowerModel


# Dataset dimensions
num_users = 6040
num_movies = 3706

# Create model
model = TwoTowerModel(
    num_users=num_users,
    num_movies=num_movies,
    embedding_dim=32
)

# Sample user and movie IDs (zero-based)
user_ids = torch.tensor([0, 1, 2])
movie_ids = torch.tensor([10, 20, 30])

# Run model
scores = model(user_ids, movie_ids)

print("Similarity scores:", scores)
print("Output shape:", scores.shape)

print("\nModel created successfully!")
