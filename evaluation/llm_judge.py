"""
llm_judge.py
------------
LLM-as-judge for answer quality evaluation.
Scores each answer on accuracy (1-5) and faithfulness (1-5) using Gemini.
Compares against a brief reference answer when available.
"""

import json
import logging
import re
import time
from pathlib import Path

from agent.llm_client import call_llm

log = logging.getLogger(__name__)

JUDGE_SYSTEM = """You are an expert evaluator of academic research answers.
Score answers on a 1-5 scale for two dimensions:
1. Accuracy: How factually correct and complete is the answer?
2. Faithfulness: Are all claims explicitly supported by citations?

Output ONLY valid JSON.
"""

JUDGE_PROMPT = """Question: {question}

Answer to evaluate:
{answer}

Question type: {q_type}

Evaluate this answer:
- Accuracy (1-5): Is the answer factually correct and complete? 
  - 5: Fully correct, addresses all aspects
  - 3: Partially correct, misses some aspects
  - 1: Incorrect or completely off-topic
- Faithfulness (1-5): Are claims supported by inline citations [arXiv:XXXX]?
  - 5: Every key claim has a citation
  - 3: Some claims uncited
  - 1: No citations or uncited hallucinations

Output JSON:
{{
  "accuracy": 1-5,
  "faithfulness": 1-5,
  "reasoning": "Brief explanation",
  "major_gaps": ["missing aspect 1", ...]
}}
"""


def judge_answer(
    question: str,
    answer: str,
    q_type: str = "factoid",
) -> dict:
    """
    Score a single answer. Returns dict with accuracy, faithfulness, reasoning.
    """
    if not answer or answer.strip() == "Insufficient evidence in corpus.":
        return {
            "accuracy": 1,
            "faithfulness": 5,  # vacuously faithful
            "reasoning": "No answer provided (insufficient evidence).",
            "major_gaps": [],
        }

    prompt = JUDGE_PROMPT.format(
        question=question[:500],
        answer=answer[:2000],
        q_type=q_type,
    )

    try:
        response = call_llm(prompt, system=JUDGE_SYSTEM)
        json_match = re.search(r"\{.*?\}", response, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            return {
                "accuracy": max(1, min(5, int(data.get("accuracy", 3)))),
                "faithfulness": max(1, min(5, int(data.get("faithfulness", 3)))),
                "reasoning": str(data.get("reasoning", ""))[:300],
                "major_gaps": data.get("major_gaps", [])[:5],
            }
    except Exception as e:
        log.warning(f"LLM judge failed: {e}")

    return {"accuracy": 3, "faithfulness": 3, "reasoning": "Judgment failed.", "major_gaps": []}


def judge_predictions_file(
    config_name: str,
    predictions_dir: Path,
    questions_file: Path,
    output_dir: Path,
    limit: int = None,
) -> list[dict]:
    """
    Judge all predictions for a config. Saves scored results.
    Returns list of scored dicts.
    """
    pred_file = predictions_dir / f"{config_name}.jsonl"
    if not pred_file.exists():
        log.error(f"Predictions file not found: {pred_file}")
        return []

    # Load questions for type info
    questions = {}
    if questions_file.exists():
        with open(questions_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    q = json.loads(line)
                    questions[q["id"]] = q

    scored_results = []
    with open(pred_file, encoding="utf-8") as f:
        preds = [json.loads(l) for l in f if l.strip()]

    if limit:
        preds = preds[:limit]

    log.info(f"Judging {len(preds)} predictions for config={config_name}")

    for i, pred in enumerate(preds):
        qid = pred.get("id", f"q{i:02d}")
        q_info = questions.get(qid, {})
        q_type = q_info.get("type", "factoid")
        question = pred.get("question", q_info.get("question", ""))
        answer = pred.get("answer", "")

        log.info(f"  [{i+1}/{len(preds)}] Judging {qid} ({q_type})...")
        scores = judge_answer(question, answer, q_type=q_type)

        scored_results.append({
            **pred,
            "judge_accuracy": scores["accuracy"],
            "judge_faithfulness": scores["faithfulness"],
            "judge_reasoning": scores["reasoning"],
            "judge_gaps": scores["major_gaps"],
        })

        # Small delay between judge calls
        time.sleep(2)

    # Save scored results
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"{config_name}_scored.jsonl"
    with open(output_file, "w", encoding="utf-8") as f:
        for r in scored_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log.info(f"Scored results saved to {output_file}")
    return scored_results
