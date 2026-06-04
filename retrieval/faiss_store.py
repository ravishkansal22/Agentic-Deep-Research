"""
faiss_store.py
--------------
Builds and queries a FAISS index over chunk embeddings.
Uses IndexFlatIP (exact inner product) — correct for normalized embeddings (cosine sim).
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import Optional

import faiss

# ── Setup ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FAISS_DIR = DATA_DIR / "faiss_index"
FAISS_INDEX_FILE = FAISS_DIR / "index.faiss"
CHUNK_IDS_FILE = DATA_DIR / "chunk_ids.json"
CHUNKS_FILE = DATA_DIR / "chunks.json"

FAISS_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


class FAISSStore:
    """FAISS index wrapper for dense retrieval."""

    def __init__(self):
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunk_ids: list[str] = []
        self.chunk_map: dict[str, dict] = {}  # chunk_id → chunk dict

    def build(self, embeddings: np.ndarray, chunk_ids: list[str], chunks: list[dict], force: bool = False):
        """Build and save FAISS index."""
        if FAISS_INDEX_FILE.exists() and not force:
            log.info("FAISS index already exists. Call load() to use it.")
            return

        assert len(embeddings) == len(chunk_ids), "Mismatch between embeddings and chunk_ids"

        dim = embeddings.shape[1]
        log.info(f"Building FAISS IndexFlatIP (dim={dim}, n={len(embeddings):,})")

        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))
        self.chunk_ids = chunk_ids
        self.chunk_map = {c["chunk_id"]: c for c in chunks}

        # Save index
        faiss.write_index(self.index, str(FAISS_INDEX_FILE))

        # Save chunk_ids alongside (needed for lookup)
        with open(FAISS_DIR / "chunk_ids.json", "w") as f:
            json.dump(chunk_ids, f)

        log.info(f"FAISS index saved to {FAISS_INDEX_FILE}")
        log.info(f"Index size: {self.index.ntotal:,} vectors")

    def load(self, chunks: Optional[list[dict]] = None):
        """Load index from disk."""
        if not FAISS_INDEX_FILE.exists():
            raise FileNotFoundError(f"FAISS index not found at {FAISS_INDEX_FILE}. Run build_index.py first.")

        log.info(f"Loading FAISS index from {FAISS_INDEX_FILE}...")
        self.index = faiss.read_index(str(FAISS_INDEX_FILE))

        ids_path = FAISS_DIR / "chunk_ids.json"
        with open(ids_path) as f:
            self.chunk_ids = json.load(f)

        if chunks is None:
            with open(CHUNKS_FILE, encoding="utf-8") as f:
                chunks = json.load(f)
        self.chunk_map = {c["chunk_id"]: c for c in chunks}

        log.info(f"FAISS index loaded: {self.index.ntotal:,} vectors, {len(self.chunk_ids):,} IDs")

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> list[dict]:
        """
        Search FAISS index. Returns list of chunk dicts with 'faiss_score' field.
        """
        if self.index is None:
            raise RuntimeError("Index not loaded. Call build() or load() first.")

        q = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk_id = self.chunk_ids[idx]
            chunk = self.chunk_map.get(chunk_id)
            if chunk:
                results.append({**chunk, "faiss_score": float(score)})

        return results


# Singleton for reuse across agent calls
_faiss_store_instance: Optional[FAISSStore] = None


def get_faiss_store(chunks: Optional[list[dict]] = None) -> FAISSStore:
    """Get or initialize the global FAISS store."""
    global _faiss_store_instance
    if _faiss_store_instance is None:
        _faiss_store_instance = FAISSStore()
        _faiss_store_instance.load(chunks=chunks)
    return _faiss_store_instance
