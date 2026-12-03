
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

DATA_DIR = Path("data/processed")

# Load training data
train = pd.read_csv(DATA_DIR / "train.csv")

print("Original training shape:", train.shape)

# Create binary labels
train["label"] = (train["Rating"] >= 4).astype("float32")

# Extract user IDs, movie IDs and labels
user_ids = torch.tensor(
    train["user_idx"].to_numpy(),
    dtype=torch.long
)

movie_ids = torch.tensor(
    train["movie_idx"].to_numpy(),
    dtype=torch.long
)

labels = torch.tensor(
    train["label"].to_numpy(),
    dtype=torch.float32
)

# Create PyTorch dataset
dataset = TensorDataset(
    user_ids,
    movie_ids,
    labels
)

# Create batches
dataloader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=True
)

# Display information
print("\n===== TRAINING DATA =====")
print("Total examples:", len(dataset))
print("Positive examples:", int(labels.sum().item()))
print("Negative examples:", int((labels == 0).sum().item()))

print("\n===== FIRST BATCH =====")

for batch_users, batch_movies, batch_labels in dataloader:
    print("User IDs shape:", batch_users.shape)
    print("Movie IDs shape:", batch_movies.shape)
    print("Labels shape:", batch_labels.shape)

    print("\nSample user IDs:", batch_users[:5])
    print("Sample movie IDs:", batch_movies[:5])
    print("Sample labels:", batch_labels[:5])

    break

print("\nTraining data preparation completed!")
