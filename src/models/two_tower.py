
import torch
import torch.nn as nn


class TwoTowerModel(nn.Module):

    def __init__(
        self,
        num_users,
        num_movies,
        embedding_dim=32
    ):
        super().__init__()

        # User Tower
        self.user_embedding = nn.Embedding(
            num_users,
            embedding_dim
        )

        # Movie Tower
        self.movie_embedding = nn.Embedding(
            num_movies,
            embedding_dim
        )

    def forward(self, user_ids, movie_ids):

        # Convert IDs into embeddings
        user_vectors = self.user_embedding(user_ids)

        movie_vectors = self.movie_embedding(movie_ids)

        # Calculate similarity
        scores = torch.sum(
            user_vectors * movie_vectors,
            dim=1
        )

        return scores
