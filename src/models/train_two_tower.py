
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from two_tower import TwoTowerModel


# Reproducibility
torch.manual_seed(42)

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

device = torch.device("cpu")

# Load training data
train = pd.read_csv(
    DATA_DIR / "two_tower_training.csv"
)

validation = pd.read_csv(
    DATA_DIR / "validation.csv"
)

validation["label"] = (
    validation["Rating"] >= 4
).astype("float32")


# Load movie genre features
genre_features = np.load(
    ARTIFACT_DIR / "movie_genre_features.npy"
)

genre_features = torch.tensor(
    genre_features,
    dtype=torch.float32
)

num_genres = genre_features.shape[1]


# Create datasets
def create_dataset(data):

    user_ids = torch.tensor(
        data["user_idx"].to_numpy(),
        dtype=torch.long
    )

    movie_ids = torch.tensor(
        data["movie_idx"].to_numpy(),
        dtype=torch.long
    )

    labels = torch.tensor(
        data["label"].to_numpy(),
        dtype=torch.float32
    )

    genres = genre_features[movie_ids]

    return TensorDataset(
        user_ids,
        movie_ids,
        genres,
        labels
    )


train_dataset = create_dataset(train)
validation_dataset = create_dataset(validation)


# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=0
)


# Initialize model
model = TwoTowerModel(
    num_users=6040,
    num_movies=3706,
    embedding_dim=32,
    num_genres=num_genres
).to(device)


# Loss and optimizer
criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# Training
epochs = 5

print("Starting Genre-Enhanced Two-Tower training...\n")

for epoch in range(epochs):

    model.train()
    total_train_loss = 0

    for users, movies, genres, labels in train_loader:

        users = users.to(device)
        movies = movies.to(device)
        genres = genres.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        scores = model(users, movies, genres)

        loss = criterion(scores, labels)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * len(labels)

    avg_train_loss = (
        total_train_loss / len(train_dataset)
    )


    # Validation
    model.eval()
    total_validation_loss = 0

    with torch.no_grad():

        for users, movies, genres, labels in validation_loader:

            users = users.to(device)
            movies = movies.to(device)
            genres = genres.to(device)
            labels = labels.to(device)

            scores = model(users, movies, genres)

            loss = criterion(scores, labels)

            total_validation_loss += (
                loss.item() * len(labels)
            )

    avg_validation_loss = (
        total_validation_loss / len(validation_dataset)
    )

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Training Loss: {avg_train_loss:.4f} "
        f"Validation Loss: {avg_validation_loss:.4f}"
    )


# Save model checkpoint
model_path = ARTIFACT_DIR / "two_tower_model.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "num_users": 6040,
        "num_movies": 3706,
        "embedding_dim": 32,
        "num_genres": num_genres
    },
    model_path
)

print("\nGenre-Enhanced training completed!")
print("Model saved at:", model_path)
