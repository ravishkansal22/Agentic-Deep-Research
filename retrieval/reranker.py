"""
reranker.py
-----------
Cross-encoder reranker using ms-marco-MiniLM-L-6-v2.
Takes top-K candidates from hybrid retriever and reranks them.
CPU-friendly: 6-layer model, ~23M params.
"""

import logging
from typing import Optional

from sentence_transformers import CrossEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Cross-encoder reranker."""

    def __init__(self):
        self.model: Optional[CrossEncoder] = None

    def load(self):
        if self.model is None:
            log.info(f"Loading reranker model: {RERANKER_MODEL}")
            self.model = CrossEncoder(RERANKER_MODEL, max_length=512)
            log.info("Reranker loaded.")

    def rerank(self, query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
        """
        Rerank chunks by relevance to query.
        Returns top_k chunks sorted by cross-encoder score.
        """
        if not chunks:
            return []

        if self.model is None:
            self.load()

        # Prepare (query, passage) pairs
        pairs = [(query, c["text"]) for c in chunks]

        # Score all pairs
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Attach scores and sort
        scored = [(float(s), c) for s, c in zip(scores, chunks)]
        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, chunk in scored[:top_k]:
            results.append({**chunk, "reranker_score": score})

        return results


# Singleton
_reranker_instance: Optional[Reranker] = None


def get_reranker() -> Reranker:
    """Get or initialize the global Reranker."""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = Reranker()
        _reranker_instance.load()
    return _reranker_instance
