
import pandas as pd
import numpy as np
from pathlib import Path

# File paths
DATA_PATH = Path("data/processed/movies_processed.csv")
OUTPUT_PATH = Path("artifacts/movie_genre_features.npy")
GENRES_PATH = Path("artifacts/genre_names.txt")

# Load movies
movies = pd.read_csv(DATA_PATH)

# Extract all unique genres
all_genres = sorted(
    set(
        genre
        for row in movies["Genres"].dropna()
        for genre in row.split("|")
    )
)

# Create genre-to-index mapping
genre_to_idx = {
    genre: idx
    for idx, genre in enumerate(all_genres)
}

# Create feature matrix
num_movies = int(movies["movie_idx"].max()) + 1
genre_features = np.zeros(
    (num_movies, len(all_genres)),
    dtype=np.float32
)

# Fill genre features
for _, row in movies.dropna(subset=["movie_idx"]).iterrows():
    movie_idx = int(row["movie_idx"])

    for genre in row["Genres"].split("|"):
        genre_idx = genre_to_idx[genre]
        genre_features[movie_idx, genre_idx] = 1.0

# Save outputs
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

np.save(OUTPUT_PATH, genre_features)

with open(GENRES_PATH, "w", encoding="utf-8") as file:
    file.write("\n".join(all_genres))

print("===== GENRE FEATURE RESULTS =====")
print("Number of movies:", num_movies)
print("Number of genres:", len(all_genres))
print("Feature matrix shape:", genre_features.shape)
print("Toy Story genre vector:", genre_features[0])
print("\nGenre features saved successfully!")
