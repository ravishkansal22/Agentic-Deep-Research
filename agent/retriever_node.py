"""
retriever_node.py
-----------------
Orchestrates retrieval for a list of sub-questions.
Uses hybrid or dense retriever + optional reranker.
Returns deduplicated chunks with provenance.
"""

import logging
from typing import Optional

from agent.configs import AgentConfig

log = logging.getLogger(__name__)


def retrieve_for_question(
    query: str,
    config: AgentConfig,
    existing_chunk_ids: Optional[set] = None,
) -> list[dict]:
    """
    Retrieve chunks for a single query using the configured retriever.

    Args:
        query: The search query (sub-question or refined query)
        config: Agent configuration flags
        existing_chunk_ids: Set of chunk IDs already retrieved (for dedup)

    Returns:
        List of chunk dicts, deduplicated against existing_chunk_ids
    """
    # Select retriever based on config
    if config.use_hybrid:
        from retrieval.hybrid_retriever import get_hybrid_retriever
        retriever = get_hybrid_retriever()
    else:
        from retrieval.hybrid_retriever import get_dense_retriever
        retriever = get_dense_retriever()

    # Retrieve candidates
    candidates = retriever.retrieve(query, top_k=config.top_k_retrieve)

    # Rerank if enabled
    if config.use_reranker and candidates:
        from retrieval.reranker import get_reranker
        reranker = get_reranker()
        candidates = reranker.rerank(query, candidates, top_k=config.top_k_rerank)
    else:
        candidates = candidates[:config.top_k_rerank]

    # Deduplicate against already-retrieved chunks
    if existing_chunk_ids:
        candidates = [c for c in candidates if c["chunk_id"] not in existing_chunk_ids]

    log.info(f"  Retrieved {len(candidates)} chunks for: '{query[:60]}...'")
    return candidates


def retrieve_for_sub_questions(
    sub_questions: list[str],
    config: AgentConfig,
) -> tuple[list[dict], int]:
    """
    Retrieve chunks for all sub-questions, deduplicating across them.

    Returns:
        (all_chunks, tool_call_count)
    """
    all_chunks = []
    seen_ids: set[str] = set()
    tool_calls = 0

    for sq in sub_questions:
        chunks = retrieve_for_question(sq, config, existing_chunk_ids=seen_ids)
        for c in chunks:
            seen_ids.add(c["chunk_id"])
            all_chunks.append(c)
        tool_calls += 1

    log.info(f"Total retrieved: {len(all_chunks)} unique chunks ({tool_calls} retrieval calls)")
    return all_chunks, tool_calls
