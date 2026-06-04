"""
configs.py
----------
Ablation configuration flags for the agent.
Each config name maps to a set of boolean feature flags.

Usage:
  from agent.configs import get_config
  cfg = get_config("full_agent")
  cfg.use_planner  # True
  cfg.use_reflector  # True
"""

from dataclasses import dataclass
from typing import Literal

ConfigName = Literal[
    "full_agent",
    "no_planner",
    "no_reflector",
    "no_reranker",
    "no_hybrid",
    "no_citation_verifier",
    "baseline_rag",
]

ALL_CONFIGS: list[ConfigName] = [
    "full_agent",
    "no_planner",
    "no_reflector",
    "no_reranker",
    "no_hybrid",
    "no_citation_verifier",
    "baseline_rag",
]


@dataclass
class AgentConfig:
    name: str
    use_planner: bool         # Decompose question into sub-questions
    use_reflector: bool       # Reflection loop to check evidence sufficiency
    use_hybrid: bool          # BM25 + FAISS hybrid retrieval (False = FAISS only)
    use_reranker: bool        # Cross-encoder reranker
    use_citation_verifier: False # Citation grounding verification
    max_reflection_iters: int = 1
    top_k_retrieve: int = 20    # candidates per retrieval call
    top_k_rerank: int = 5       # final chunks after reranking

    def describe(self) -> str:
        components = []
        if self.use_planner:
            components.append("Planner")
        if self.use_reflector:
            components.append(f"Reflector(max={self.max_reflection_iters})")
        components.append("Hybrid-Retrieval" if self.use_hybrid else "Dense-Retrieval")
        if self.use_reranker:
            components.append("Reranker")
        if self.use_citation_verifier:
            components.append("CitationVerifier")
        return " → ".join(components)


# ── Config definitions ────────────────────────────────────────────────────────
CONFIGS: dict[str, AgentConfig] = {
    "full_agent": AgentConfig(
        name="full_agent",
        use_planner=True,
        use_reflector=True,
        use_hybrid=True,
        use_reranker=True,
        use_citation_verifier=True,
    ),
    "no_planner": AgentConfig(
        name="no_planner",
        use_planner=False,
        use_reflector=True,
        use_hybrid=True,
        use_reranker=True,
        use_citation_verifier=True,
    ),
    "no_reflector": AgentConfig(
        name="no_reflector",
        use_planner=True,
        use_reflector=False,
        use_hybrid=True,
        use_reranker=True,
        use_citation_verifier=True,
    ),
    "no_reranker": AgentConfig(
        name="no_reranker",
        use_planner=True,
        use_reflector=True,
        use_hybrid=True,
        use_reranker=False,
        use_citation_verifier=True,
    ),
    "no_hybrid": AgentConfig(
        name="no_hybrid",
        use_planner=True,
        use_reflector=True,
        use_hybrid=False,  # FAISS only
        use_reranker=True,
        use_citation_verifier=True,
    ),
    "no_citation_verifier": AgentConfig(
        name="no_citation_verifier",
        use_planner=True,
        use_reflector=True,
        use_hybrid=True,
        use_reranker=True,
        use_citation_verifier=False,
    ),
    "baseline_rag": AgentConfig(
        name="baseline_rag",
        use_planner=False,
        use_reflector=False,
        use_hybrid=False,   # FAISS only
        use_reranker=False,
        use_citation_verifier=False,
        top_k_retrieve=5,
        top_k_rerank=5,
    ),
}


def get_config(name: str) -> AgentConfig:
    if name not in CONFIGS:
        raise ValueError(f"Unknown config '{name}'. Valid: {list(CONFIGS.keys())}")
    return CONFIGS[name]
