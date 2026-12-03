
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("data/raw/ml-1m")

# Load data
ratings = pd.read_csv(
    DATA_DIR / "ratings.dat",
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

movies = pd.read_csv(
    DATA_DIR / "movies.dat",
    sep="::",
    engine="python",
    names=["MovieID", "Title", "Genres"],
    encoding="latin-1"
)

# Create a folder for EDA charts
output_dir = Path("artifacts/eda")
output_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------
# Chart 1: Rating distribution
# --------------------------------

rating_counts = ratings["Rating"].value_counts().sort_index()

plt.figure(figsize=(7, 4))
rating_counts.plot(kind="bar")

plt.title("Movie Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(output_dir / "rating_distribution.png")
plt.show()
plt.close()

# --------------------------------
# Chart 2: Top 10 most-rated movies
# --------------------------------

movie_counts = ratings["MovieID"].value_counts().head(10)

top_movies = movies[
    movies["MovieID"].isin(movie_counts.index)
].copy()

top_movies["RatingCount"] = top_movies["MovieID"].map(movie_counts)
top_movies = top_movies.sort_values("RatingCount")

plt.figure(figsize=(10, 6))
plt.barh(top_movies["Title"], top_movies["RatingCount"])

plt.title("Top 10 Most-Rated Movies")
plt.xlabel("Number of Ratings")
plt.ylabel("Movie")
plt.tight_layout()

plt.savefig(output_dir / "top_movies.png")
plt.show()
plt.close()

# --------------------------------
# Chart 3: User activity distribution
# --------------------------------

user_activity = ratings.groupby("UserID").size()

plt.figure(figsize=(8, 4))
plt.hist(user_activity, bins=30)

plt.title("User Rating Activity")
plt.xlabel("Number of Ratings per User")
plt.ylabel("Number of Users")
plt.tight_layout()

plt.savefig(output_dir / "user_activity.png")
plt.show()
plt.close()

# --------------------------------
# Chart 4: Genre distribution
# --------------------------------

genre_counts = (
    movies["Genres"]
    .str.split("|")
    .explode()
    .value_counts()
)

plt.figure(figsize=(10, 5))
genre_counts.sort_values().plot(kind="barh")

plt.title("Movie Genre Distribution")
plt.xlabel("Number of Movies")
plt.ylabel("Genre")
plt.tight_layout()

plt.savefig(output_dir / "genre_distribution.png")
plt.show()
plt.close()

print("All four EDA charts created successfully!")
print("Chart location:", output_dir.resolve())
