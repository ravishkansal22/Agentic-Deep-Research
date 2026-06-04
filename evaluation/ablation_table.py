
import json
import csv
import logging
import argparse
import sys
from pathlib import Path

# =========================================================
# PATH SETUP
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

log = logging.getLogger(__name__)

# =========================================================
# DIRECTORIES
# =========================================================

PREDICTIONS_DIR = BASE_DIR / "predictions"

SCORED_DIR = (
    PREDICTIONS_DIR / "scored"
)

REPORT_DIR = BASE_DIR / "report"

REPORT_DIR.mkdir(exist_ok=True)

# =========================================================
# IMPORTS
# =========================================================

from agent.configs import ALL_CONFIGS

from evaluation.metrics import (
    compute_metrics_for_prediction,
    aggregate_metrics,
)

# =========================================================
# LOAD PREDICTIONS
# =========================================================

def load_preds(
    config_name: str,
    use_scored: bool = False
) -> list[dict]:

    if use_scored:

        file_path = (
            SCORED_DIR /
            f"{config_name}_scored.jsonl"
        )

    else:

        file_path = (
            PREDICTIONS_DIR /
            f"{config_name}.jsonl"
        )

    if not file_path.exists():

        log.warning(
            f"Missing file: {file_path}"
        )

        return []

    preds = []

    with open(file_path, encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if line:

                preds.append(
                    json.loads(line)
                )

    return preds

# =========================================================
# BUILD TABLE
# =========================================================

def build_table(
    use_scored: bool = False
) -> list[dict]:

    table_rows = []

    for config_name in ALL_CONFIGS:

        preds = load_preds(
            config_name,
            use_scored=use_scored
        )

        if not preds:

            log.warning(
                f"No predictions for {config_name}"
            )

            continue

        # =================================================
        # REMOVE FAILED PREDICTIONS
        # =================================================

        valid_preds = [
            p for p in preds
            if not p.get("error")
        ]

        if not valid_preds:

            continue

        # =================================================
        # COMPUTE METRICS
        # =================================================

        metrics_list = [

            compute_metrics_for_prediction(p)

            for p in valid_preds
        ]

        agg = aggregate_metrics(metrics_list)

        agg["config"] = config_name

        # =================================================
        # LLM JUDGE SCORES
        # =================================================

        if use_scored:

            judge_accuracies = [

                p.get("judge_accuracy", 0)

                for p in valid_preds

                if "judge_accuracy" in p
            ]

            judge_faithfulnesses = [

                p.get(
                    "judge_faithfulness",
                    0
                )

                for p in valid_preds

                if "judge_faithfulness" in p
            ]

            if judge_accuracies:

                agg["avg_judge_accuracy"] = round(
                    sum(judge_accuracies)
                    / len(judge_accuracies),
                    3
                )

            if judge_faithfulnesses:

                agg["avg_judge_faithfulness"] = round(
                    sum(judge_faithfulnesses)
                    / len(judge_faithfulnesses),
                    3
                )

        agg["n_valid"] = len(valid_preds)

        agg["n_total"] = len(preds)

        table_rows.append(agg)

    # =====================================================
    # SORT BY JUDGE ACCURACY
    # =====================================================

    if table_rows:

        table_rows = sorted(
            table_rows,
            key=lambda x: x.get(
                "avg_judge_accuracy",
                0
            ),
            reverse=True
        )

    return table_rows

# =========================================================
# PRINT MARKDOWN TABLE
# =========================================================

def print_markdown_table(
    rows: list[dict],
    use_scored: bool = False
):

    if not rows:

        print("No data to display.")

        return

    cols = [

        ("config", "Config"),

        (
            "avg_citation_precision",
            "Cit. Prec."
        ),

        (
            "avg_citation_recall",
            "Cit. Recall"
        ),

        (
            "avg_faithfulness",
            "Faithfulness"
        ),

        (
            "avg_latency_s",
            "Latency (s)"
        ),

        (
            "avg_tool_calls",
            "Tool Calls"
        ),

        (
            "avg_answer_length",
            "Ans Len"
        ),

        (
            "avg_reflection_iterations",
            "Reflect. Iters"
        ),

        ("n_valid", "N"),
    ]

    # =====================================================
    # INSERT JUDGE SCORES
    # =====================================================

    if use_scored:

        cols.insert(
            3,
            (
                "avg_judge_accuracy",
                "Judge Acc."
            )
        )

        cols.insert(
            4,
            (
                "avg_judge_faithfulness",
                "Judge Faith."
            )
        )

    # =====================================================
    # TABLE HEADER
    # =====================================================

    header = " | ".join(
        label for _, label in cols
    )

    separator = " | ".join(
        "---" for _ in cols
    )

    md_lines = [

        f"| {header} |",

        f"| {separator} |"
    ]

    # =====================================================
    # TABLE ROWS
    # =====================================================

    for row in rows:

        values = []

        for key, _ in cols:

            val = row.get(key, "—")

            if isinstance(val, float):

                values.append(
                    f"{val:.3f}"
                )

            else:

                values.append(str(val))

        md_lines.append(
            "| " + " | ".join(values) + " |"
        )

    md_table = "\n".join(md_lines)

    print("\n")
    print("=" * 90)
    print("ABLATION RESULTS")
    print("=" * 90)
    print(md_table)
    print()

    # =====================================================
    # SAVE MARKDOWN
    # =====================================================

    table_file = (
        REPORT_DIR /
        "ablation_table.md"
    )

    with open(
        table_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("# Ablation Results\n\n")

        f.write(md_table + "\n")

    log.info(
        f"Markdown table saved to {table_file}"
    )

    return md_table

# =========================================================
# SAVE CSV
# =========================================================

def save_csv(rows: list[dict]):

    if not rows:

        return

    csv_file = (
        REPORT_DIR /
        "ablation_table.csv"
    )

    all_keys = list(rows[0].keys())

    with open(
        csv_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=all_keys,
            extrasaction="ignore"
        )

        writer.writeheader()

        writer.writerows(rows)

    log.info(
        f"CSV saved to {csv_file}"
    )

# =========================================================
# PER QUESTION TYPE BREAKDOWN
# =========================================================

def print_per_type_breakdown(
    use_scored: bool = False
):

    print("\n")
    print("=" * 90)
    print("PER QUESTION TYPE BREAKDOWN")
    print("=" * 90)
    print()

    for config_name in ALL_CONFIGS:

        preds = load_preds(
            config_name,
            use_scored=use_scored
        )

        if not preds:

            continue

        by_type = {}

        for p in preds:

            q_type = p.get(
                "type",
                "unknown"
            )

            by_type.setdefault(
                q_type,
                []
            ).append(p)

        print(f"Config: {config_name}")

        for q_type, type_preds in sorted(
            by_type.items()
        ):

            metrics = [

                compute_metrics_for_prediction(p)

                for p in type_preds
            ]

            agg = aggregate_metrics(metrics)

            prec = agg.get(
                "avg_citation_precision",
                0
            )

            faith = agg.get(
                "avg_faithfulness",
                0
            )

            lat = agg.get(
                "avg_latency_s",
                0
            )

            tool_calls = agg.get(
                "avg_tool_calls",
                0
            )

            print(
                f"  {q_type:12s}: "
                f"n={len(type_preds)}, "
                f"cit_prec={prec:.3f}, "
                f"faith={faith:.3f}, "
                f"lat={lat:.1f}s, "
                f"tools={tool_calls:.1f}"
            )

        print()

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate ablation comparison table"
    )

    parser.add_argument(
        "--scored",
        action="store_true",
        help="Use LLM judged scores"
    )

    parser.add_argument(
        "--per-type",
        action="store_true",
        help="Show question type breakdown"
    )

    args = parser.parse_args()

    rows = build_table(
        use_scored=args.scored
    )

    print("\n=== ABLATION COMPARISON TABLE ===")

    print_markdown_table(
        rows,
        use_scored=args.scored
    )

    save_csv(rows)

    if args.per_type:

        print_per_type_breakdown(
            use_scored=args.scored
        )
