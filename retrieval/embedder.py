"""
embedder.py
-----------
Generates dense embeddings for all chunks using BAAI/bge-small-en-v1.5.
Saves embeddings as numpy array to data/embeddings.npy
"""

import json
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# ── Setup ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_FILE = DATA_DIR / "chunks.json"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npy"
CHUNK_IDS_FILE = DATA_DIR / "chunk_ids.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 256
# BGE models benefit from this prefix for retrieval tasks
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_model() -> SentenceTransformer:
    log.info(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    log.info("Model loaded.")
    return model


def embed_chunks(force: bool = False) -> tuple[np.ndarray, list[str]]:
    """
    Embed all chunks. Returns (embeddings, chunk_ids).
    Skips if already done unless force=True.
    """
    if EMBEDDINGS_FILE.exists() and CHUNK_IDS_FILE.exists() and not force:
        log.info("Embeddings already exist. Loading from disk...")
        embeddings = np.load(EMBEDDINGS_FILE)
        with open(CHUNK_IDS_FILE) as f:
            chunk_ids = json.load(f)
        log.info(f"Loaded {len(chunk_ids):,} embeddings, shape {embeddings.shape}")
        return embeddings, chunk_ids

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"chunks.json not found at {CHUNKS_FILE}. Run chunker.py first.")

    log.info(f"Loading chunks from {CHUNKS_FILE}...")
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    log.info(f"Loaded {len(chunks):,} chunks")

    model = load_model()

    texts = [c["text"] for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]

    log.info(f"Embedding {len(texts):,} chunks in batches of {BATCH_SIZE}...")
    log.info("This may take 30–90 minutes on CPU.")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,  # normalize for cosine similarity via dot product
        convert_to_numpy=True,
    )

    log.info(f"Embedding complete. Shape: {embeddings.shape}")

    # Save
    np.save(EMBEDDINGS_FILE, embeddings)
    with open(CHUNK_IDS_FILE, "w") as f:
        json.dump(chunk_ids, f)

    log.info(f"Saved embeddings to {EMBEDDINGS_FILE}")
    log.info(f"Saved chunk IDs to {CHUNK_IDS_FILE}")

    return embeddings, chunk_ids


def embed_query(query: str, model: SentenceTransformer) -> np.ndarray:
    """Embed a single query string with BGE query prefix."""
    prefixed = QUERY_PREFIX + query
    return model.encode(
        [prefixed],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-embed even if already done")
    args = parser.parse_args()
    embed_chunks(force=args.force)
