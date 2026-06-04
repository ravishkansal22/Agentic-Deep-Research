"""
hybrid_retriever.py
-------------------
Combines BM25 (lexical) and FAISS (dense) results using
Reciprocal Rank Fusion (RRF).

RRF formula: score(d) = sum_r [1 / (k + rank_r(d))]
k=60 is the standard default (Cormack et al., 2009).

Can optionally skip BM25 (dense-only mode for no_hybrid ablation).
"""

import logging
import numpy as np
from pathlib import Path
from typing import Optional

from sentence_transformers import SentenceTransformer

from retrieval.bm25_store import BM25Store, get_bm25_store
from retrieval.faiss_store import FAISSStore, get_faiss_store
from retrieval.embedder import QUERY_PREFIX

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

RRF_K = 60
TOP_K_CANDIDATES = 20  # candidates per ranker before fusion


class HybridRetriever:
    """
    Hybrid retriever: BM25 + FAISS with RRF fusion.
    Supports dense-only mode for ablation.
    """

    def __init__(
        self,
        use_bm25: bool = True,
        top_k_candidates: int = TOP_K_CANDIDATES,
        rrf_k: int = RRF_K,
    ):
        self.use_bm25 = use_bm25
        self.top_k_candidates = top_k_candidates
        self.rrf_k = rrf_k

        self._embed_model: Optional[SentenceTransformer] = None
        self._bm25: Optional[BM25Store] = None
        self._faiss: Optional[FAISSStore] = None

    def _load(self):
        """Lazy-load all components."""
        if self._faiss is None:
            self._faiss = get_faiss_store()
        if self.use_bm25 and self._bm25 is None:
            self._bm25 = get_bm25_store()
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            from retrieval.embedder import MODEL_NAME
            log.info(f"Loading embedding model: {MODEL_NAME}")
            self._embed_model = SentenceTransformer(MODEL_NAME)

    def _embed_query(self, query: str) -> np.ndarray:
        prefixed = QUERY_PREFIX + query
        vec = self._embed_model.encode(
            [prefixed], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        return vec

    def _rrf_fuse(
        self,
        bm25_results: list[dict],
        faiss_results: list[dict],
    ) -> list[dict]:
        """
        Apply RRF to merge BM25 and FAISS ranked lists.
        Returns unified list sorted by RRF score.
        """
        scores: dict[str, float] = {}
        all_chunks: dict[str, dict] = {}

        # BM25 contributions
        for rank, chunk in enumerate(bm25_results):
            cid = chunk["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            all_chunks[cid] = chunk

        # FAISS contributions
        for rank, chunk in enumerate(faiss_results):
            cid = chunk["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            all_chunks[cid] = chunk

        # Sort by RRF score
        sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)

        results = []
        for cid in sorted_ids:
            chunk = {**all_chunks[cid], "rrf_score": scores[cid]}
            results.append(chunk)

        return results

    def retrieve(self, query: str, top_k: int = 20) -> list[dict]:
        """
        Retrieve top_k chunks for a query using hybrid RRF.
        Returns chunks with rrf_score, faiss_score, and optionally bm25_score.
        """
        self._load()

        # Dense retrieval (always on)
        query_vec = self._embed_query(query)
        faiss_results = self._faiss.search(query_vec, top_k=self.top_k_candidates)

        if not self.use_bm25:
            # Dense-only mode
            for i, chunk in enumerate(faiss_results):
                chunk["rrf_score"] = 1.0 / (self.rrf_k + i + 1)
            return faiss_results[:top_k]

        # Lexical retrieval
        bm25_results = self._bm25.search(query, top_k=self.top_k_candidates)

        # RRF fusion
        fused = self._rrf_fuse(bm25_results, faiss_results)
        return fused[:top_k]


# ── Module-level singletons ───────────────────────────────────────────────────
_hybrid_retriever: Optional[HybridRetriever] = None
_dense_retriever: Optional[HybridRetriever] = None


def get_hybrid_retriever() -> HybridRetriever:
    """Full hybrid retriever (BM25 + FAISS + RRF)."""
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = HybridRetriever(use_bm25=True)
    return _hybrid_retriever


def get_dense_retriever() -> HybridRetriever:
    """Dense-only retriever (FAISS only, for no_hybrid ablation)."""
    global _dense_retriever
    if _dense_retriever is None:
        _dense_retriever = HybridRetriever(use_bm25=False)
    return _dense_retriever
