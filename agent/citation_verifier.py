"""
citation_verifier.py
--------------------
Verifies that each citation in the answer is actually supported by the retrieved evidence.
Removes or flags unsupported claims.
"""

import json
import logging
import re
from typing import NamedTuple

from agent.llm_client import call_llm

log = logging.getLogger(__name__)

VERIFIER_SYSTEM = """You are a rigorous citation fact-checker for academic answers.
Your task is to verify that each cited claim in an answer is actually supported
by the provided source passages.

A claim is SUPPORTED if:
- The cited passage explicitly states the fact (exact or paraphrased)
- The cited arXiv ID corresponds to a passage that contains supporting text

A claim is UNSUPPORTED if:
- The cited passage does not mention the claimed fact
- The arXiv ID is cited but no passage from that paper was retrieved
- The claim is a generalization not present in any passage

Output ONLY valid JSON.
"""

VERIFIER_PROMPT = """Answer to verify:
{answer}

Available retrieved passages (grouped by arXiv ID):
{passages}

For each arXiv ID cited in the answer, verify whether the claims attributed to it
are supported by the corresponding passage.

Output JSON:
{{
  "verified_citations": ["2404.14219", ...],
  "unsupported_citations": ["2405.99999", ...],
  "overall_faithfulness": 0.0-1.0,
  "issues": ["list of specific unsupported claims"]
}}
"""


class VerificationResult(NamedTuple):
    verified_ids: list[str]
    unsupported_ids: list[str]
    faithfulness: float
    issues: list[str]
    cleaned_answer: str


def _group_passages_by_arxiv(chunks: list[dict]) -> str:
    """Group and format passages by arXiv ID."""
    grouped: dict[str, list[str]] = {}
    for chunk in chunks:
        aid = chunk.get("arxiv_id", "unknown")
        text = chunk.get("text", "")[:400]
        grouped.setdefault(aid, []).append(text)

    lines = []
    for aid, texts in grouped.items():
        lines.append(f"arXiv:{aid}:")
        for t in texts[:2]:  # max 2 passages per paper
            lines.append(f"  > {t[:300]}")
    return "\n".join(lines)


def _remove_unsupported_citations(answer: str, unsupported_ids: list[str]) -> str:
    """Remove citations for unsupported papers from the answer text."""
    for aid in unsupported_ids:
        # Remove [arXiv:XXXX.XXXXX] patterns for unsupported IDs
        pattern = rf"\[arXiv:{re.escape(aid)}\]"
        answer = re.sub(pattern, f"[unverified:{aid}]", answer)
    return answer


def verify_citations(answer: str, chunks: list[dict]) -> VerificationResult:
    """
    Verify citations in the answer against retrieved evidence.

    Returns VerificationResult with verified/unsupported IDs and cleaned answer.
    """
    # Extract all cited IDs from answer
    cited_ids = list(set(re.findall(r"arXiv:(\d{4}\.\d{4,5})", answer)))

    if not cited_ids:
        return VerificationResult(
            verified_ids=[],
            unsupported_ids=[],
            faithfulness=1.0,
            issues=[],
            cleaned_answer=answer,
        )

    # IDs that appear in our retrieved chunks
    retrieved_ids = set(c.get("arxiv_id", "") for c in chunks)
    # Immediately flag IDs not in retrieved set
    not_retrieved = [aid for aid in cited_ids if aid not in retrieved_ids]

    passages_text = _group_passages_by_arxiv(chunks)

    prompt = VERIFIER_PROMPT.format(answer=answer[:3000], passages=passages_text)

    try:
        response = call_llm(prompt, system=VERIFIER_SYSTEM)

        json_match = re.search(r"\{.*?\}", response, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            verified = data.get("verified_citations", [])
            unsupported = data.get("unsupported_citations", []) + not_retrieved
            unsupported = list(set(unsupported))
            faithfulness = float(data.get("overall_faithfulness", 0.8))
            issues = data.get("issues", [])

            cleaned = _remove_unsupported_citations(answer, unsupported)

            log.info(
                f"Citation verification: {len(verified)} verified, "
                f"{len(unsupported)} unsupported, "
                f"faithfulness={faithfulness:.2f}"
            )
            if issues:
                for issue in issues[:3]:
                    log.warning(f"  Issue: {issue[:100]}")

            return VerificationResult(
                verified_ids=verified,
                unsupported_ids=unsupported,
                faithfulness=faithfulness,
                issues=issues,
                cleaned_answer=cleaned,
            )

    except Exception as e:
        log.warning(f"Citation verifier failed: {e}. Returning unverified answer.")

    # On failure: mark not-retrieved IDs as unsupported, keep the rest
    return VerificationResult(
        verified_ids=[aid for aid in cited_ids if aid in retrieved_ids],
        unsupported_ids=not_retrieved,
        faithfulness=0.8,
        issues=[],
        cleaned_answer=_remove_unsupported_citations(answer, not_retrieved),
    )
