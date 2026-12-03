
import pandas as pd
from pathlib import Path

# Locate the dataset folder from the project root
DATA_DIR = Path("data/raw/ml-1m")

# Define column names because the files have no header row
ratings_columns = ["UserID", "MovieID", "Rating", "Timestamp"]

movies_columns = ["MovieID", "Title", "Genres"]

users_columns = ["UserID", "Gender", "Age", "Occupation", "ZipCode"]

# Load only the first 5 rows initially to keep memory usage low
ratings = pd.read_csv(
    DATA_DIR / "ratings.dat",
    sep="::",
    engine="python",
    names=ratings_columns,
    nrows=5
)

movies = pd.read_csv(
    DATA_DIR / "movies.dat",
    sep="::",
    engine="python",
    names=movies_columns,
    encoding="latin-1",
    nrows=5
)

users = pd.read_csv(
    DATA_DIR / "users.dat",
    sep="::",
    engine="python",
    names=users_columns,
    nrows=5
)

# Display the sample data
print("\n----- RATINGS DATA -----")
print(ratings)

print("\n----- MOVIES DATA -----")
print(movies)

print("\n----- USERS DATA -----")
print(users)

# Display column information
print("\n----- DATASET COLUMNS -----")
print("Ratings:", ratings.columns.tolist())
print("Movies:", movies.columns.tolist())
print("Users:", users.columns.tolist())
