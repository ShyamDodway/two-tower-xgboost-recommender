
# Two-Stage Movie Recommendation System

A personalized movie recommendation system built using a Two-Tower Neural Network and FAISS-based candidate retrieval, using the MovieLens 1M dataset.

## Project Overview

This project explores a two-stage recommendation architecture:

1. **Candidate Retrieval:** A Two-Tower Neural Network learns user and movie embeddings using PyTorch.
2. **Similarity Search:** FAISS retrieves movies based on user-movie embedding similarity.
3. **Recommendation Filtering:** Previously watched movies are excluded from the recommendation results.

## Current Features

- MovieLens 1M dataset preprocessing
- Exploratory Data Analysis (EDA)
- Chronological train, validation, and test splitting
- Popularity-based recommendation baseline
- Two-Tower Neural Network architecture
- User and movie embedding generation
- FAISS similarity-based retrieval
- Filtering of previously watched movies
- Top-10 unseen movie recommendations

## Dataset

MovieLens 1M dataset:
- 1,000,209 ratings
- 6,040 users
- 3,883 movies in the original catalog
- 3,706 movies with ratings

Dataset source: https://grouplens.org/datasets/movielens/1m/

## Tech Stack

- Python
- PyTorch
- FAISS
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Project Structure

```text
two-tower-xgboost-recommender/
├── data/
├── notebooks/
├── src/
│   ├── data/
│   ├── models/
│   └── retrieval/
├── artifacts/
├── api/
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd two-tower-xgboost-recommender
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download and extract the MovieLens 1M dataset into:

```text
data/raw/ml-1m/
```

Run the scripts in the following order:

```bash
python src/data/inspect_dataset.py
python src/data/dataset_overview.py
python src/data/visualize_dataset.py
python src/data/preprocess_data.py
python src/data/split_data.py
python src/models/popularity_baseline.py
python src/models/test_two_tower.py
python src/models/prepare_training_data.py
python src/models/train_two_tower.py
python src/models/extract_embeddings.py
python src/retrieval/build_faiss_index.py
python src/retrieval/recommend.py
```

## Development Status

Implemented:
- Data preprocessing and exploration
- Popularity baseline
- Two-Tower model training
- Embedding extraction
- FAISS candidate retrieval
- Previously watched movie filtering

Planned:
- XGBoost-based re-ranking
- NDCG@K and Recall@K evaluation
- Cold-start recommendation strategies
- FastAPI deployment
- Docker integration

## Author

Shyam Dodway
