
import faiss
import numpy as np
from pathlib import Path

ARTIFACT_DIR = Path("artifacts")

# Load normalized movie embeddings
movie_embeddings = np.load(
    ARTIFACT_DIR / "movie_embeddings.npy"
)

# FAISS requires float32 vectors
movie_embeddings = np.ascontiguousarray(
    movie_embeddings.astype("float32")
)

# Get embedding dimensions
embedding_dim = movie_embeddings.shape[1]

# Create exact inner-product index
index = faiss.IndexFlatIP(embedding_dim)

# Add all movie embeddings
index.add(movie_embeddings)

# Save FAISS index
faiss.write_index(
    index,
    str(ARTIFACT_DIR / "movie_faiss.index")
)

print("===== FAISS INDEX RESULTS =====")
print("Number of movies indexed:", index.ntotal)
print("Embedding dimensions:", embedding_dim)

print("\nFAISS index saved successfully!")
