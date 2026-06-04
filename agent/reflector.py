"""
reflector.py
------------
Judges whether the retrieved evidence is sufficient to answer the question.
If not, generates a refined/gap query for another retrieval iteration.
"""

import json
import logging
import re
from typing import NamedTuple

from agent.llm_client import call_llm

log = logging.getLogger(__name__)

REFLECTOR_SYSTEM = """You are a retrieval quality checker.

Your job is ONLY to determine whether the retrieved passages contain enough evidence.

Do NOT use outside knowledge.

Be conservative and concise.

Return ONLY valid JSON.
"""


REFLECTOR_PROMPT = """Research question: {question}

Retrieved passages:
{passages}

Evaluate whether these passages provide sufficient evidence to write a complete, 
well-cited answer to the question.

Consider:
1. Are the key concepts/papers/methods mentioned in the question present in the passages?
2. Is there enough specific detail (numbers, names, mechanisms) to answer factually?
3. Are there important gaps that would require additional retrieval?

Output JSON with this exact format:
{{
  "sufficient": true/false,
  "confidence": 0.0-1.0,
  "reasoning": "Brief explanation of why evidence is/isn't sufficient",
  "gap_query": "Specific search query to fill the gap (empty string if sufficient)"
}}
"""


class ReflectionResult(NamedTuple):
    sufficient: bool
    confidence: float
    reasoning: str
    gap_query: str


def _format_passages(chunks: list[dict], max_chars: int = 6000) -> str:
    """Format retrieved chunks for the reflector prompt."""
    lines = []
    total = 0
    for i, chunk in enumerate(chunks):
        arxiv_id = chunk.get("arxiv_id", "unknown")
        title = chunk.get("title", "Unknown")[:60]
        text = chunk.get("text", "")[:300]  # truncate long chunks
        entry = f"[{i+1}] ({arxiv_id}) {title}\n{text}\n"
        if total + len(entry) > max_chars:
            lines.append(f"... ({len(chunks) - i} more passages truncated)")
            break
        lines.append(entry)
        total += len(entry)
    return "\n".join(lines)


def reflect(question: str, chunks: list[dict]) -> ReflectionResult:
    """
    Assess evidence sufficiency for the given question.
    Returns ReflectionResult with sufficient flag and gap_query.
    """
    if not chunks:
        return ReflectionResult(
            sufficient=False,
            confidence=0.0,
            reasoning="No evidence retrieved yet.",
            gap_query=question,
        )

    passages_text = _format_passages(chunks)
    prompt = REFLECTOR_PROMPT.format(question=question, passages=passages_text)

    try:
        response = call_llm(prompt, system=REFLECTOR_SYSTEM)

        # Parse JSON response
        json_match = re.search(r"\{.*?\}", response, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            result = ReflectionResult(
                sufficient=bool(data.get("sufficient", False)),
                confidence=float(data.get("confidence", 0.5)),
                reasoning=str(data.get("reasoning", "")),
                gap_query=str(data.get("gap_query", "")),
            )
            log.info(
                f"Reflection: {'✓ Sufficient' if result.sufficient else '✗ Insufficient'} "
                f"(confidence={result.confidence:.2f})"
            )
            if not result.sufficient and result.gap_query:
                log.info(f"  Gap query: '{result.gap_query[:80]}'")
            return result

    except Exception as e:
        log.warning(f"Reflector parsing failed: {e}. Assuming sufficient.")

    # Default to sufficient if parsing fails (avoid infinite loop)
    return ReflectionResult(
        sufficient=True,
        confidence=0.5,
        reasoning="Reflection parsing failed; proceeding with available evidence.",
        gap_query="",
    )
