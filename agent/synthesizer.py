import logging
import re

from agent.llm_client import call_llm

log = logging.getLogger(__name__)


SYNTHESIZER_SYSTEM = """You are a grounded academic research assistant.

You MUST answer ONLY using the provided sources.

RULES:
1. Every important claim MUST include a citation
2. Use citation format [Source X]
3. Do NOT use outside knowledge
4. Do NOT invent facts
5. If evidence is insufficient, explicitly say so
6. Keep answers concise and grounded
7. Prefer direct evidence over speculation
"""




SYNTHESIZER_PROMPT = """Question: {question}

Evidence passages:
{passages}

Write a comprehensive answer using ONLY the evidence above.
Cite every factual claim with [Source 1], [Source 2], etc. format.
Available arXiv IDs: {arxiv_ids}
"""


def _format_passages_for_synthesis(chunks: list[dict], max_chars: int = 4000) -> str:
    """Format chunks with full text for synthesis."""
    lines = []
    total = 0
    for i, chunk in enumerate(chunks):
        arxiv_id = chunk.get("arxiv_id", "unknown")
        title = chunk.get("title", "Unknown")[:80]
        page = chunk.get("page", "?")
        text = chunk.get("text", "")[:350]
        entry = f"""
        [Source {i+1}]
        Title: {title}
        arXiv: {arxiv_id}

        {text}
        """
        if total + len(entry) > max_chars:
            lines.append(f"\n[{len(chunks) - i} more passages available but truncated for length]")
            break
        lines.append(entry)
        total += len(entry)
    return "\n".join(lines)


def synthesize(question: str, chunks: list[dict]) -> tuple[str, list[str]]:
    """
    Generate a grounded answer with inline citations.

    Returns:
        (answer_text, cited_arxiv_ids)
    """
    if not chunks:
        return "Insufficient evidence in corpus.", []

    passages_text = _format_passages_for_synthesis(chunks)
    arxiv_ids = list(set(c.get("arxiv_id", "") for c in chunks if c.get("arxiv_id")))
    arxiv_ids_str = ", ".join(arxiv_ids)

    prompt = SYNTHESIZER_PROMPT.format(
        question=question,
        passages=passages_text,
        arxiv_ids=arxiv_ids_str,
    )

    try:
        answer = call_llm(prompt, system=SYNTHESIZER_SYSTEM)

        # Extract cited arXiv IDs from answer
        cited_ids = re.findall(r"arXiv:(\d{4}\.\d{4,5})", answer)
        cited_ids = list(set(cited_ids))

        log.info(f"Synthesizer produced {len(answer):,} char answer with {len(cited_ids)} citations")
        return answer, cited_ids

    except Exception as e:
        log.error(f"Synthesizer failed: {e}")
        return f"Synthesis failed due to error: {e}", []
