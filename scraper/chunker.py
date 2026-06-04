"""
chunker.py
----------
Splits parsed paper text into overlapping chunks for retrieval.
Strategy:
  - Sliding window: 512 tokens / 128 token overlap
  - Sentence-boundary aware (no mid-sentence splits)
  - Each chunk tagged with: arxiv_id, title, page, chunk_id, text

Output: data/chunks.json (list of chunk dicts)
"""

import json
import logging
import argparse
import re
from pathlib import Path
from tqdm import tqdm

# ── Setup ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PARSED_DIR = DATA_DIR / "parsed"
CHUNKS_FILE = DATA_DIR / "chunks.json"
METADATA_FILE = DATA_DIR / "metadata.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Chunking parameters (in characters, not tokens — avoids tiktoken dependency during chunking)
# ~4 chars/token → 512 tokens ≈ 2048 chars, 128 tokens ≈ 512 chars overlap
CHUNK_SIZE_CHARS = 2000
CHUNK_OVERLAP_CHARS = 400
MIN_CHUNK_CHARS = 200  # discard very short chunks


def split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences using simple regex.
    Handles common academic text patterns.
    """
    # Split on sentence-ending punctuation followed by whitespace + capital
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\(\[])", text)
    # Further split on double newlines (paragraph breaks)
    result = []
    for sent in sentences:
        parts = sent.split("\n\n")
        result.extend(p.strip() for p in parts if p.strip())
    return result


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """
    Sliding window chunking at sentence boundaries.
    Returns list of chunk strings.
    """
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)

        if current_len + sent_len > chunk_size and current_chunk:
            # Save current chunk
            chunk_text = " ".join(current_chunk)
            if len(chunk_text) >= MIN_CHUNK_CHARS:
                chunks.append(chunk_text)

            # Build overlap: keep sentences until we have overlap chars
            overlap_sents = []
            overlap_len = 0
            for s in reversed(current_chunk):
                if overlap_len + len(s) <= overlap:
                    overlap_sents.insert(0, s)
                    overlap_len += len(s)
                else:
                    break
            current_chunk = overlap_sents
            current_len = overlap_len

        current_chunk.append(sent)
        current_len += sent_len

    # Don't forget the last chunk
    if current_chunk:
        chunk_text_str = " ".join(current_chunk)
        if len(chunk_text_str) >= MIN_CHUNK_CHARS:
            chunks.append(chunk_text_str)

    return chunks


def chunk_paper(parsed: dict, metadata: dict) -> list[dict]:
    """
    Chunk a single parsed paper and return list of chunk dicts.
    Processes page-by-page to preserve page provenance.
    """
    arxiv_id = parsed["arxiv_id"]
    title = parsed.get("title", metadata.get("title", "Unknown"))
    abstract = metadata.get("abstract", "")
    authors = metadata.get("authors", [])
    published = metadata.get("published", "")

    chunks = []
    chunk_idx = 0

    # Add abstract as its own chunk (high-value signal)
    if abstract and len(abstract) >= MIN_CHUNK_CHARS:
        chunks.append({
            "chunk_id": f"{arxiv_id}_abstract",
            "arxiv_id": arxiv_id,
            "title": title,
            "authors": authors[:5],
            "published": published,
            "page": 0,
            "chunk_index": chunk_idx,
            "text": f"Title: {title}\n\nAbstract: {abstract}",
            "char_count": len(abstract),
            "source": "abstract",
        })
        chunk_idx += 1

    # Chunk each page
    for page_data in parsed.get("pages", []):
        page_num = page_data["page"]
        page_text = page_data["text"]

        page_chunks = chunk_text(page_text)
        for chunk_str in page_chunks:
            chunks.append({
                "chunk_id": f"{arxiv_id}_p{page_num}_c{chunk_idx}",
                "arxiv_id": arxiv_id,
                "title": title,
                "authors": authors[:5],
                "published": published,
                "page": page_num,
                "chunk_index": chunk_idx,
                "text": chunk_str,
                "char_count": len(chunk_str),
                "source": "body",
            })
            chunk_idx += 1

    return chunks


def build_chunks(force: bool = False):
    """Build chunks.json from all parsed papers."""
    if CHUNKS_FILE.exists() and not force:
        log.info(f"chunks.json already exists. Use --force to rebuild.")
        with open(CHUNKS_FILE) as f:
            existing = json.load(f)
        log.info(f"Existing chunks: {len(existing):,}")
        return

    if not METADATA_FILE.exists():
        log.error("metadata.json not found. Run arxiv_collector.py and pdf_parser.py first.")
        return

    with open(METADATA_FILE, encoding="utf-8") as f:
        metadata_list = json.load(f)
    meta_map = {p["arxiv_id"]: p for p in metadata_list}

    parsed_files = list(PARSED_DIR.glob("*.json"))
    log.info(f"Parsed papers found: {len(parsed_files)}")

    all_chunks = []
    papers_processed = 0
    papers_skipped = 0

    for parsed_path in tqdm(parsed_files, desc="Chunking papers"):
        arxiv_id = parsed_path.stem
        try:
            with open(parsed_path, encoding="utf-8") as f:
                parsed = json.load(f)
        except Exception as e:
            log.warning(f"  Error reading {parsed_path}: {e}")
            papers_skipped += 1
            continue

        metadata = meta_map.get(arxiv_id, {})
        chunks = chunk_paper(parsed, metadata)

        if chunks:
            all_chunks.extend(chunks)
            papers_processed += 1
        else:
            papers_skipped += 1

    log.info(f"\n✓ Papers chunked: {papers_processed} | Skipped: {papers_skipped}")
    log.info(f"Total chunks: {len(all_chunks):,}")

    # Average chunks per paper
    if papers_processed > 0:
        avg = len(all_chunks) / papers_processed
        log.info(f"Average chunks per paper: {avg:.1f}")

    # Save
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False)
    log.info(f"Saved to {CHUNKS_FILE}")

    # Print sample
    if all_chunks:
        sample = all_chunks[0]
        log.info(f"\nSample chunk:")
        log.info(f"  ID: {sample['chunk_id']}")
        log.info(f"  Title: {sample['title'][:60]}")
        log.info(f"  Page: {sample['page']}")
        log.info(f"  Chars: {sample['char_count']}")
        log.info(f"  Text: {sample['text'][:200]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Chunker")
    parser.add_argument("--force", action="store_true", help="Rebuild chunks.json from scratch")
    args = parser.parse_args()
    build_chunks(force=args.force)
