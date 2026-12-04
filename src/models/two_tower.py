
import torch
import torch.nn as nn


class TwoTowerModel(nn.Module):

    def __init__(
        self,
        num_users,
        num_movies,
        embedding_dim=32,
        num_genres=18
    ):
        super().__init__()

        # User embedding
        self.user_embedding = nn.Embedding(
            num_users,
            embedding_dim
        )

        # Movie ID embedding
        self.movie_embedding = nn.Embedding(
            num_movies,
            embedding_dim
        )

        # Genre feature projection
        self.genre_projection = nn.Linear(
            num_genres,
            embedding_dim,
            bias=False
        )

        # Learnable biases
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)

        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

    def forward(self, user_ids, movie_ids, genre_features):

        user_vectors = self.user_embedding(user_ids)

        movie_id_vectors = self.movie_embedding(movie_ids)

        genre_vectors = self.genre_projection(genre_features)

        # Combine movie ID and genre information
        movie_vectors = movie_id_vectors + genre_vectors

        # Dot product
        scores = torch.sum(
            user_vectors * movie_vectors,
            dim=1
        )

        # Add biases
        scores = (
            scores
            + self.user_bias(user_ids).squeeze(1)
            + self.movie_bias(movie_ids).squeeze(1)
        )

        return scores
