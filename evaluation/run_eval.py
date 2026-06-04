

import json
import logging
import time
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

QUESTIONS_FILE = BASE_DIR / "eval" / "questions.jsonl"
PREDICTIONS_DIR = BASE_DIR / "predictions"
SCORED_DIR = BASE_DIR / "predictions" / "scored"
PREDICTIONS_DIR.mkdir(exist_ok=True)

from agent.configs import ALL_CONFIGS


def load_questions(limit: int = None) -> list[dict]:
    """Load evaluation questions from JSONL file."""
    questions = []
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    if limit:
        questions = questions[:limit]
    return questions


def run_config(
    config_name: str,
    questions: list[dict],
    overwrite: bool = False,
) -> list[dict]:
    from agent.graph import run_agent

    pred_file = PREDICTIONS_DIR / f"{config_name}.jsonl"

    existing_ids = set()
    existing_preds = []
    if pred_file.exists() and not overwrite:
        with open(pred_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    pred = json.loads(line)
                    existing_ids.add(pred.get("id"))
                    existing_preds.append(pred)
        if existing_ids:
            log.info(f"Resuming: {len(existing_ids)} questions already done for {config_name}")

    results = list(existing_preds)
    remaining = [q for q in questions if q["id"] not in existing_ids]

    log.info(f"\n{'='*60}")
    log.info(f"CONFIG: {config_name}")
    log.info(f"Questions to run: {len(remaining)} (of {len(questions)} total)")
    log.info(f"{'='*60}")

    for i, q in enumerate(remaining):
        qid = q["id"]
        question = q["question"]
        q_type = q.get("type", "factoid")

        log.info(f"\n[{i+1}/{len(remaining)}] {qid} ({q_type}): {question[:80]}...")

        try:
            result = run_agent(question, config_name=config_name)
            pred = {
                "id": qid,
                "config": config_name,
                "type": q_type,
                "question": question,
                "answer": result["answer"],
                "citations": result["citations"],
                "latency_s": result["latency_s"],
                "tool_calls": result["tool_calls"],
                "sub_questions": result.get("sub_questions", []),
                "reflection_iterations": result.get("reflection_iterations", 0),
                "retrieved_chunk_ids": result.get("retrieved_chunk_ids", []),
                "faithfulness": result.get("faithfulness", 1.0),
            }

            with open(pred_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")

            results.append(pred)
            log.info(
                f"  ✓ Done in {result['latency_s']}s | "
                f"citations={len(result['citations'])} | "
                f"tool_calls={result['tool_calls']}"
            )

        except Exception as e:
            log.error(f"  ✗ Failed for {qid}: {e}")

            error_pred = {
                "id": qid,
                "config": config_name,
                "type": q_type,
                "question": question,
                "answer": f"ERROR: {str(e)}",
                "citations": [],
                "latency_s": 0,
                "tool_calls": 0,
                "sub_questions": [],
                "reflection_iterations": 0,
                "retrieved_chunk_ids": [],
                "faithfulness": 0.0,
                "error": str(e),
            }
            with open(pred_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(error_pred, ensure_ascii=False) + "\n")
            results.append(error_pred)

        if i < len(remaining) - 1:
            time.sleep(2)

    log.info(f"\n✓ Config {config_name} complete: {len(results)} predictions saved to {pred_file}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run evaluation")
    parser.add_argument("--config", "-c", help="Single config to run")
    parser.add_argument("--all-configs", action="store_true", help="Run all 7 configs")
    parser.add_argument("--limit", "-n", type=int, help="Limit number of questions")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions")
    parser.add_argument("--judge", action="store_true", help="Run LLM judge after evaluation")
    args = parser.parse_args()

    if not args.config and not args.all_configs:
        parser.print_help()
        sys.exit(1)

    questions = load_questions(limit=args.limit)
    log.info(f"Loaded {len(questions)} questions")

    configs_to_run = ALL_CONFIGS if args.all_configs else [args.config]

    for config_name in configs_to_run:
        preds = run_config(config_name, questions, overwrite=args.overwrite)

        if args.judge and preds:
            log.info(f"\nRunning LLM judge for {config_name}...")
            from evaluation.llm_judge import judge_predictions_file
            judge_predictions_file(
                config_name=config_name,
                predictions_dir=PREDICTIONS_DIR,
                questions_file=QUESTIONS_FILE,
                output_dir=SCORED_DIR,
            )

    log.info("\n✓ Evaluation complete!")
    log.info(f"Predictions saved to: {PREDICTIONS_DIR}")
    log.info("\nNext step:")
    log.info("  python evaluation/ablation_table.py")


if __name__ == "__main__":
    main()
