
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/ml-1m")

# Define dataset columns
ratings_columns = ["UserID", "MovieID", "Rating", "Timestamp"]
movies_columns = ["MovieID", "Title", "Genres"]
users_columns = ["UserID", "Gender", "Age", "Occupation", "ZipCode"]

# Use memory-efficient data types
ratings = pd.read_csv(
    DATA_DIR / "ratings.dat",
    sep="::",
    engine="python",
    names=ratings_columns,
    dtype={
        "UserID": "int32",
        "MovieID": "int32",
        "Rating": "int8",
        "Timestamp": "int32"
    }
)

movies = pd.read_csv(
    DATA_DIR / "movies.dat",
    sep="::",
    engine="python",
    names=movies_columns,
    encoding="latin-1"
)

users = pd.read_csv(
    DATA_DIR / "users.dat",
    sep="::",
    engine="python",
    names=users_columns
)

# 1. Dataset shapes
print("\n===== DATASET SHAPES =====")
print("Ratings:", ratings.shape)
print("Movies:", movies.shape)
print("Users:", users.shape)

# 2. Unique users and movies
print("\n===== UNIQUE COUNTS =====")
print("Unique users:", ratings["UserID"].nunique())
print("Unique rated movies:", ratings["MovieID"].nunique())
print("Movies in movie file:", movies["MovieID"].nunique())

# 3. Rating distribution
print("\n===== RATING DISTRIBUTION =====")
print(ratings["Rating"].value_counts().sort_index())

# 4. Average rating
print("\n===== AVERAGE RATING =====")
print(ratings["Rating"].mean())

# 5. Missing values
print("\n===== MISSING VALUES =====")
print("Ratings:\n", ratings.isnull().sum())
print("Movies:\n", movies.isnull().sum())
print("Users:\n", users.isnull().sum())

# 6. Duplicate records
print("\n===== DUPLICATE RECORDS =====")
print("Duplicate ratings:", ratings.duplicated().sum())
print(
    "Duplicate user-movie pairs:",
    ratings.duplicated(subset=["UserID", "MovieID"]).sum()
)

# 7. Top 10 most-rated movies
print("\n===== TOP 10 MOST-RATED MOVIES =====")

movie_counts = ratings["MovieID"].value_counts().head(10)

top_movies = movies[
    movies["MovieID"].isin(movie_counts.index)
].copy()

top_movies["RatingCount"] = top_movies["MovieID"].map(movie_counts)

top_movies = top_movies.sort_values(
    "RatingCount", ascending=False
)

print(top_movies[["Title", "RatingCount"]].to_string(index=False))
