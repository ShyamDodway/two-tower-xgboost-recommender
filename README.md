# Two-Stage Movie Recommendation System

A personalized movie recommendation system built using **PyTorch, Two-Tower Neural Networks, FAISS, XGBoost, and FastAPI** on the MovieLens 1M dataset.

The system uses a two-stage recommendation architecture: retrieve relevant movie candidates using neural embeddings, then re-rank them using an XGBoost ranking model.

## Project Overview

Traditional recommendation systems can struggle to efficiently retrieve and rank personalized recommendations from a large catalog.

This project implements a two-stage recommendation pipeline:

1. **Candidate Retrieval:** A Two-Tower Neural Network learns user and movie embeddings, incorporating movie genre features.
2. **Similarity Search:** FAISS performs efficient inner-product similarity search to retrieve up to 500 candidate movies per user.
3. **Candidate Ranking:** An XGBoost Ranker reorders retrieved candidates using similarity, popularity, rating statistics, and genre features.
4. **Recommendation Filtering:** Previously rated movies are excluded from recommendations.
5. **API Serving:** FastAPI exposes an endpoint that returns personalized movie recommendations.

## Key Features

- MovieLens 1M dataset preprocessing and exploratory data analysis.
- Chronological train, validation, and test splitting.
- Popularity-based recommendation baseline.
- Genre-enhanced Two-Tower Neural Network using PyTorch.
- User and movie embedding generation.
- FAISS-based candidate retrieval.
- XGBoost learning-to-rank model.
- Candidate ranking using 22 features.
- Recall@K and NDCG@K evaluation.
- Filtering of previously rated movies.
- FastAPI recommendation endpoint with input validation.
- API latency benchmarking.

## Dataset

**MovieLens 1M Dataset**

- 1,000,209 ratings
- 6,040 users
- 3,883 movies in the original catalog
- 3,706 movies with ratings

Dataset source: https://grouplens.org/datasets/movielens/1m/

## Model Evaluation

The final model was evaluated against a Two-Tower retrieval-only approach and a popularity-based baseline.

### Test Results

| Metric | Two-Tower | Two-Tower + XGBoost | Popularity |
|---|---:|---:|---:|
| Recall@5 | 0.0020 | **0.0288** | 0.0179 |
| NDCG@5 | 0.0009 | **0.0181** | 0.0103 |
| Recall@10 | 0.0057 | **0.0481** | 0.0362 |
| NDCG@10 | 0.0020 | **0.0243** | 0.0163 |
| Recall@20 | 0.0125 | **0.0780** | 0.0592 |
| NDCG@20 | 0.0037 | **0.0318** | 0.0220 |

**Candidate Retrieval Coverage**

- Candidate Recall@500: 37.18%
- Retrieved positive test movies: 1,306 out of 3,513.

The XGBoost re-ranker improves ranking performance over both comparison approaches across the reported metrics.

*Evaluation note:* These results use a chronological leave-one-out test setup, with one held-out positive interaction per evaluated user. Candidate retrieval coverage limits the maximum possible performance of the re-ranking stage.

## API Performance

The recommendation API was benchmarked locally using 30 requests.

| Measurement | Result |
|---|---:|
| Requests | 30 |
| Average latency | 51.43 ms |
| P50 latency | 32.21 ms |
| P95 latency | 97.73 ms |
| HTTP status | 200 |

*Environment: Local Windows development machine. These are development measurements, not production performance guarantees.*

## API Usage

Start the FastAPI server:

```bash
uvicorn api.main:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

Get recommendations for user 0:

```http
GET /recommend/0
```

Request five recommendations:

```http
GET /recommend/0?top_k=5
```

The API returns movie IDs, titles, genres, and XGBoost ranking scores.

## Tech Stack

- **Programming:** Python
- **Deep Learning:** PyTorch
- **Recommendation Retrieval:** FAISS
- **Ranking:** XGBoost
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **API:** FastAPI, Uvicorn
- **Version Control:** Git, GitHub

## Project Structure

```text
two-tower-xgboost-recommender/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data/
│   ├── models/
│   ├── retrieval/
│   ├── ranking/
│   └── evaluation/
├── api/
│   └── main.py
├── artifacts/
├── reports/
│   └── api_benchmark.txt
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/ShyamDodway/two-tower-xgboost-recommender.git
cd two-tower-xgboost-recommender
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download MovieLens 1M from:

https://grouplens.org/datasets/movielens/1m/

Extract it into:

```text
data/raw/ml-1m/
```

### 5. Run the pipeline

Run the scripts from the project root in the following order:

```bash
python src/data/inspect_dataset.py
python src/data/dataset_overview.py
python src/data/visualize_dataset.py
python src/data/preprocess_data.py
python src/data/split_data.py
python src/data/prepare_genre_features.py

python src/models/popularity_baseline.py
python src/models/prepare_negative_sampling.py
python src/models/train_two_tower.py
python src/models/extract_embeddings.py

python src/retrieval/build_faiss_index.py
python src/retrieval/recommend.py

python src/evaluation/evaluate_popularity.py
python src/evaluation/evaluate_recommender.py

python src/ranking/prepare_ranking_data.py
python src/ranking/train_xgboost_ranker.py
python src/evaluation/evaluate_xgboost_ranker.py
```

After generating the required data and model artifacts, start the API:

```bash
uvicorn api.main:app --reload
```

**Note:** The `data/processed/` and `artifacts/` directories contain generated files and are excluded from Git. Run the pipeline to recreate them before starting the API.

## Current Development Status

**Implemented:**
- Data preprocessing and exploratory analysis.
- Popularity baseline.
- Genre-enhanced Two-Tower model.
- FAISS candidate retrieval.
- XGBoost candidate re-ranking.
- Model evaluation and comparison.
- FastAPI recommendation endpoint.
- Input validation and unseen-movie filtering.
- API latency benchmark.

**Potential future improvements:**
- Cold-start recommendation strategies.
- Improved negative sampling and ranking labels.
- Automated API testing.
- Docker integration.
- Cloud deployment and production monitoring.

## Author

**Shyam Dodway**

GitHub: https://github.com/ShyamDodway