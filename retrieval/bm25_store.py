"""
bm25_store.py
-------------
Builds and queries a BM25 index over chunk texts.
Uses rank-bm25's BM25Okapi implementation.
Persists index to disk via pickle.
"""

import json
import logging
import pickle
import re
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

# ── Setup ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_FILE = DATA_DIR / "chunks.json"
BM25_INDEX_FILE = DATA_DIR / "faiss_index" / "bm25.pkl"
BM25_IDS_FILE = DATA_DIR / "faiss_index" / "bm25_ids.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Simple stopwords for tokenization
STOPWORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "with", "as", "by", "this", "that",
    "be", "are", "was", "were", "have", "has", "had", "not", "from",
    "we", "our", "their", "they", "he", "she", "his", "her", "its",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, keep alphanumeric + hyphens, remove stopwords."""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9][a-z0-9\-]*[a-z0-9]|[a-z0-9]", text)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BM25Store:
    """BM25 index wrapper for lexical retrieval."""

    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_ids: list[str] = []
        self.chunk_map: dict[str, dict] = {}

    def build(self, chunks: list[dict], force: bool = False):
        """Build BM25 index from chunks list."""
        if BM25_INDEX_FILE.exists() and not force:
            log.info("BM25 index already exists. Call load() to use it.")
            return

        log.info(f"Building BM25 index over {len(chunks):,} chunks...")

        tokenized = [tokenize(c["text"]) for c in chunks]
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.chunk_map = {c["chunk_id"]: c for c in chunks}

        self.bm25 = BM25Okapi(tokenized)

        # Persist
        BM25_INDEX_FILE.parent.mkdir(exist_ok=True)
        with open(BM25_INDEX_FILE, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunk_ids": self.chunk_ids}, f)

        with open(BM25_IDS_FILE, "w") as f:
            json.dump(self.chunk_ids, f)

        log.info(f"BM25 index saved to {BM25_INDEX_FILE}")

    def load(self, chunks: Optional[list[dict]] = None):
        """Load BM25 index from disk."""
        if not BM25_INDEX_FILE.exists():
            raise FileNotFoundError(f"BM25 index not found at {BM25_INDEX_FILE}. Run build_index.py first.")

        log.info(f"Loading BM25 index from {BM25_INDEX_FILE}...")
        with open(BM25_INDEX_FILE, "rb") as f:
            data = pickle.load(f)

        self.bm25 = data["bm25"]
        self.chunk_ids = data["chunk_ids"]

        if chunks is None:
            with open(CHUNKS_FILE, encoding="utf-8") as f:
                chunks = json.load(f)
        self.chunk_map = {c["chunk_id"]: c for c in chunks}

        log.info(f"BM25 index loaded: {len(self.chunk_ids):,} documents")

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """
        Search BM25 index. Returns list of chunk dicts with 'bm25_score'.
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not loaded. Call build() or load() first.")

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                break
            chunk_id = self.chunk_ids[idx]
            chunk = self.chunk_map.get(chunk_id)
            if chunk:
                results.append({**chunk, "bm25_score": float(scores[idx])})

        return results


# Singleton
_bm25_store_instance: Optional[BM25Store] = None


def get_bm25_store(chunks: Optional[list[dict]] = None) -> BM25Store:
    """Get or initialize the global BM25 store."""
    global _bm25_store_instance
    if _bm25_store_instance is None:
        _bm25_store_instance = BM25Store()
        _bm25_store_instance.load(chunks=chunks)
    return _bm25_store_instance
