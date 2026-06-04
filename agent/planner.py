"""
planner.py
----------
Decomposes a complex research question into 3-5 sub-questions.
Each sub-question targets a specific retrievable aspect of the answer.
"""

import json
import logging
import re

from agent.llm_client import call_llm

log = logging.getLogger(__name__)

PLANNER_SYSTEM = """You are a research question decomposition expert.
Your job is to break down complex research questions into specific, targeted sub-questions
that can each be answered by retrieving relevant passages from a corpus of academic papers.

Rules:
- Generate 3 to 5 sub-questions
- Each sub-question should be specific and independently answerable
- Sub-questions should together cover all aspects of the original question
- Focus on factual, retrievable aspects: definitions, comparisons, benchmarks, mechanisms
- Output ONLY valid JSON, no extra text
"""

PLANNER_PROMPT = """Original question: {question}

Decompose this into 3-5 specific sub-questions. Each should target a different
aspect that can be answered by retrieving passages from academic papers.

Output format (JSON array only, no markdown):
["sub-question 1", "sub-question 2", "sub-question 3"]
"""


def plan_sub_questions(question: str) -> list[str]:
    """
    Decompose a question into sub-questions.
    Returns list of sub-question strings.
    Falls back to [original question] if parsing fails.
    """
    prompt = PLANNER_PROMPT.format(question=question)

    try:
        response = call_llm(prompt, system=PLANNER_SYSTEM)

        # Extract JSON array from response
        # Handle potential markdown code blocks
        json_match = re.search(r"\[.*?\]", response, re.DOTALL)
        if json_match:
            sub_questions = json.loads(json_match.group())
            if isinstance(sub_questions, list) and len(sub_questions) > 0:
                # Filter and clean
                sub_questions = [
                    q.strip() for q in sub_questions
                    if isinstance(q, str) and len(q.strip()) > 10
                ]
                # Limit to 5
                sub_questions = sub_questions[:5]
                log.info(f"Planner generated {len(sub_questions)} sub-questions")
                return sub_questions

    except Exception as e:
        log.warning(f"Planner failed: {e}. Using original question.")

    return [question]
