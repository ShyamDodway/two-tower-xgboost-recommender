
import pandas as pd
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

# Use CPU
device = torch.device("cpu")

# Load training and validation data
train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")

# Create binary labels
train["label"] = (train["Rating"] >= 4).astype("float32")
validation["label"] = (
    validation["Rating"] >= 4
).astype("float32")


# Convert data into PyTorch datasets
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

    return TensorDataset(user_ids, movie_ids, labels)


train_dataset = create_dataset(train)
validation_dataset = create_dataset(validation)


# Create DataLoaders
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
    embedding_dim=32
).to(device)


# Loss function and optimizer
criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# Training loop
epochs = 3

print("Starting Two-Tower training...\n")

for epoch in range(epochs):

    model.train()
    total_train_loss = 0

    for users, movies, labels in train_loader:

        users = users.to(device)
        movies = movies.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        scores = model(users, movies)

        # Calculate loss
        loss = criterion(scores, labels)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        total_train_loss += loss.item() * len(labels)

    avg_train_loss = total_train_loss / len(train_dataset)


    # Validation
    model.eval()
    total_validation_loss = 0

    with torch.no_grad():

        for users, movies, labels in validation_loader:

            scores = model(users, movies)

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


# Save trained model
model_path = ARTIFACT_DIR / "two_tower_model.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "num_users": 6040,
        "num_movies": 3706,
        "embedding_dim": 32
    },
    model_path
)

print("\nTraining completed!")
print("Model saved at:", model_path)
