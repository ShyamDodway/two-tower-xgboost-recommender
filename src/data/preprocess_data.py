
import pandas as pd
from pathlib import Path

# Dataset locations
RAW_DIR = Path("data/raw/ml-1m")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------
# 1. Load ratings
# --------------------------------

ratings = pd.read_csv(
    RAW_DIR / "ratings.dat",
    sep="::",
    engine="python",
    names=["UserID", "MovieID", "Rating", "Timestamp"],
    dtype={
        "UserID": "int32",
        "MovieID": "int32",
        "Rating": "int8",
        "Timestamp": "int32"
    }
)

# --------------------------------
# 2. Load movies
# --------------------------------

movies = pd.read_csv(
    RAW_DIR / "movies.dat",
    sep="::",
    engine="python",
    names=["MovieID", "Title", "Genres"],
    encoding="latin-1"
)

# --------------------------------
# 3. Load users
# --------------------------------

users = pd.read_csv(
    RAW_DIR / "users.dat",
    sep="::",
    engine="python",
    names=["UserID", "Gender", "Age", "Occupation", "ZipCode"]
)

# --------------------------------
# 4. Check data quality
# --------------------------------

print("Checking data quality...")

print("Missing ratings:", ratings.isnull().sum().sum())
print("Missing movies:", movies.isnull().sum().sum())
print("Missing users:", users.isnull().sum().sum())

print("Duplicate rating rows:", ratings.duplicated().sum())

duplicate_pairs = ratings.duplicated(
    subset=["UserID", "MovieID"]
).sum()

print("Duplicate user-movie pairs:", duplicate_pairs)

# --------------------------------
# 5. Create ID mappings
# --------------------------------

# Convert original user IDs into zero-based indexes
user_ids = sorted(ratings["UserID"].unique())

user_mapping = {
    original_id: index
    for index, original_id in enumerate(user_ids)
}

# Convert original movie IDs into zero-based indexes
movie_ids = sorted(ratings["MovieID"].unique())

movie_mapping = {
    original_id: index
    for index, original_id in enumerate(movie_ids)
}

ratings["user_idx"] = ratings["UserID"].map(user_mapping)
ratings["movie_idx"] = ratings["MovieID"].map(movie_mapping)

# Create corresponding indexes in metadata
users["user_idx"] = users["UserID"].map(user_mapping)
movies["movie_idx"] = movies["MovieID"].map(movie_mapping)

# --------------------------------
# 6. Save processed datasets
# --------------------------------

ratings.to_csv(
    PROCESSED_DIR / "ratings_processed.csv",
    index=False
)

movies.to_csv(
    PROCESSED_DIR / "movies_processed.csv",
    index=False
)

users.to_csv(
    PROCESSED_DIR / "users_processed.csv",
    index=False
)

# --------------------------------
# 7. Display summary
# --------------------------------

print("\nPreprocessing completed!")

print("Total ratings:", len(ratings))
print("Total users:", len(user_mapping))
print("Rated movies:", len(movie_mapping))

print("\nSample processed ratings:")
print(
    ratings[
        ["UserID", "user_idx", "MovieID", "movie_idx", "Rating"]
    ].head()
)

print("\nSaved files:")
for file in PROCESSED_DIR.iterdir():
    print(file.name)
