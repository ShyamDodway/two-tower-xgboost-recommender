
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed")

# Load training data only
train = pd.read_csv(DATA_DIR / "train.csv")

print("Training data loaded:", train.shape)

# Calculate popularity for each movie
movie_stats = (
    train.groupby("MovieID")
    .agg(
        rating_count=("Rating", "count"),
        average_rating=("Rating", "mean")
    )
    .reset_index()
)

# Calculate weighted popularity score
C = movie_stats["average_rating"].mean()
m = movie_stats["rating_count"].quantile(0.75)

movie_stats["popularity_score"] = (
    (movie_stats["rating_count"] /
     (movie_stats["rating_count"] + m))
    * movie_stats["average_rating"]
    +
    (m /
     (movie_stats["rating_count"] + m))
    * C
)

# Sort movies by popularity
popular_movies = movie_stats.sort_values(
    "popularity_score",
    ascending=False
).reset_index(drop=True)

# Add movie titles
movies = pd.read_csv(DATA_DIR / "movies_processed.csv")

popular_movies = popular_movies.merge(
    movies[["MovieID", "Title"]],
    on="MovieID",
    how="left"
)

# Display top 10 recommendations
print("\n===== TOP 10 POPULAR MOVIES =====")

print(
    popular_movies[
        ["Title", "rating_count", "average_rating",
         "popularity_score"]
    ].head(10).to_string(index=False)
)

# Save baseline recommendations
popular_movies.to_csv(
    DATA_DIR / "popularity_baseline.csv",
    index=False
)

print("\nBaseline completed!")
print("Saved: data/processed/popularity_baseline.csv")
