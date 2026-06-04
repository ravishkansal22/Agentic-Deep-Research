"""
metrics.py
----------
Computes evaluation metrics for agent predictions.

Metrics:
  - citation_precision: fraction of cited IDs present in retrieved chunks
  - citation_recall: fraction of retrieved relevant IDs that were cited
  - latency_s: wall-clock time per question
  - tool_call_count: number of retrieval calls
  - faithfulness: from citation verifier (0-1)
"""

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def citation_precision(cited_ids: list[str], retrieved_ids: list[str]) -> float:
    """
    Fraction of cited arXiv IDs that appear in the retrieved set.
    Measures: "did the agent only cite papers it actually retrieved?"
    """
    if not cited_ids:
        return 1.0  # no citations = trivially precise (but not recall)
    retrieved_set = set(retrieved_ids)
    supported = sum(1 for cid in cited_ids if cid in retrieved_set)
    return supported / len(cited_ids)


def citation_recall(cited_ids: list[str], retrieved_ids: list[str]) -> float:
    """
    Fraction of retrieved (relevant) papers that were cited.
    Measures: "did the agent use all the evidence it found?"
    Note: Without ground-truth relevant IDs, we approximate using
    the retrieved set as a proxy for 'relevant'.
    """
    if not retrieved_ids:
        return 0.0
    cited_set = set(cited_ids)
    # Deduplicate retrieved IDs
    retrieved_arxiv_ids = list(set(
        rid.split("_")[0] if "_" in rid else rid
        for rid in retrieved_ids
    ))
    cited_count = sum(1 for rid in retrieved_arxiv_ids if rid in cited_set)
    return min(cited_count / len(retrieved_arxiv_ids), 1.0)


def compute_metrics_for_prediction(pred: dict) -> dict:
    """Compute all metrics for a single prediction dict."""
    cited = pred.get("citations", [])
    retrieved_chunk_ids = pred.get("retrieved_chunk_ids", [])

    # Extract arXiv IDs from chunk IDs (format: ARXIV_ID_p{page}_c{idx})
    retrieved_arxiv_ids = list(set(
        cid.split("_")[0] for cid in retrieved_chunk_ids if cid
    ))

    return {
        "id": pred.get("id", "unknown"),
        "config": pred.get("config", "unknown"),
        "citation_precision": citation_precision(cited, retrieved_arxiv_ids),
        "citation_recall": citation_recall(cited, retrieved_arxiv_ids),
        "faithfulness": pred.get("faithfulness", 1.0),
        "latency_s": pred.get("latency_s", 0.0),
        "tool_calls": pred.get("tool_calls", 0),
        "n_citations": len(cited),
        "n_chunks_retrieved": len(retrieved_chunk_ids),
        "reflection_iterations": pred.get("reflection_iterations", 0),
        "answer_length": len(pred.get("answer", "")),
    }


def aggregate_metrics(metrics_list: list[dict]) -> dict:
    """Average all numeric metrics across a list of prediction metrics."""
    if not metrics_list:
        return {}

    numeric_keys = [
        "citation_precision", "citation_recall", "faithfulness",
        "latency_s", "tool_calls", "n_citations", "n_chunks_retrieved",
        "reflection_iterations", "answer_length",
    ]

    agg = {}
    for key in numeric_keys:
        values = [m[key] for m in metrics_list if key in m]
        if values:
            agg[f"avg_{key}"] = round(sum(values) / len(values), 4)

    agg["n_questions"] = len(metrics_list)
    agg["config"] = metrics_list[0].get("config", "unknown") if metrics_list else "unknown"
    return agg


def load_predictions(config_name: str, predictions_dir: Path) -> list[dict]:
    """Load predictions from a JSONL file."""
    pred_file = predictions_dir / f"{config_name}.jsonl"
    if not pred_file.exists():
        log.warning(f"Predictions file not found: {pred_file}")
        return []

    preds = []
    with open(pred_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                preds.append(json.loads(line))
    return preds
