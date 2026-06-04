"""
pdf_parser.py
-------------
Extracts clean text from downloaded PDF files using PyMuPDF (fitz).
Handles multi-column layouts, removes headers/footers, and saves
per-paper text to data/parsed/<arxiv_id>.json

Output per paper:
  {
    "arxiv_id": "2404.14219",
    "title": "Mem0: ...",
    "pages": [
      {"page": 1, "text": "..."},
      ...
    ],
    "full_text": "...",
    "char_count": 12345
  }
"""

import os
import json
import logging
import argparse
import re
from pathlib import Path
from tqdm import tqdm

import fitz  # PyMuPDF

# ── Setup ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
PARSED_DIR = DATA_DIR / "parsed"
METADATA_FILE = DATA_DIR / "metadata.json"

PARSED_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Minimum characters per page to consider it meaningful content
MIN_PAGE_CHARS = 80


def clean_text(text: str) -> str:
    """Clean extracted text: normalize whitespace, remove junk."""
    # Remove null bytes and weird control chars
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Normalize ligatures
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    text = text.replace("ﬃ", "ffi").replace("ﬄ", "ffl")
    # Collapse excessive whitespace within lines
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove lines that are just numbers (page numbers)
    lines = text.split("\n")
    lines = [l for l in lines if not re.fullmatch(r"\s*\d+\s*", l)]
    return "\n".join(lines).strip()


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text from PDF page by page.
    Uses PyMuPDF's 'text' extraction which handles most layouts.
    Returns list of {page, text} dicts for pages with meaningful content.
    """
    pages = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            # Use "text" mode — handles most academic papers well
            text = page.get_text("text")
            text = clean_text(text)
            if len(text) >= MIN_PAGE_CHARS:
                pages.append({"page": page_num + 1, "text": text})
        doc.close()
    except Exception as e:
        log.warning(f"  Error reading {pdf_path}: {e}")
    return pages


def parse_paper(arxiv_id: str, title: str, pdf_path: str) -> dict | None:
    """Parse a single PDF and return structured output."""
    output_path = PARSED_DIR / f"{arxiv_id}.json"
    if output_path.exists():
        return None  # already parsed, skip

    pages = extract_text_from_pdf(pdf_path)
    if not pages:
        log.warning(f"  No usable text from {arxiv_id}")
        return None

    full_text = "\n\n".join(p["text"] for p in pages)

    result = {
        "arxiv_id": arxiv_id,
        "title": title,
        "pages": pages,
        "full_text": full_text,
        "char_count": len(full_text),
        "page_count": len(pages),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)

    return result


def parse_all(force: bool = False):
    """Parse all downloaded PDFs referenced in metadata.json."""
    if not METADATA_FILE.exists():
        log.error(f"metadata.json not found at {METADATA_FILE}")
        log.error("Run arxiv_collector.py first.")
        return

    with open(METADATA_FILE, encoding="utf-8") as f:
        metadata = json.load(f)

    papers_with_pdfs = [p for p in metadata if p.get("pdf_path")]
    log.info(f"Papers with PDFs: {len(papers_with_pdfs)} / {len(metadata)}")

    if force:
        # Clear existing parsed files
        for f in PARSED_DIR.glob("*.json"):
            f.unlink()
        log.info("Cleared existing parsed files.")

    success = 0
    skipped = 0
    failed = []

    for paper in tqdm(papers_with_pdfs, desc="Parsing PDFs"):
        arxiv_id = paper["arxiv_id"]
        title = paper.get("title", "Unknown")
        pdf_path = paper["pdf_path"]

        if not Path(pdf_path).exists():
            log.warning(f"  PDF not found: {pdf_path}")
            failed.append(arxiv_id)
            continue

        output_path = PARSED_DIR / f"{arxiv_id}.json"
        if output_path.exists() and not force:
            skipped += 1
            continue

        result = parse_paper(arxiv_id, title, pdf_path)
        if result:
            success += 1
            log.debug(f"  Parsed {arxiv_id}: {result['char_count']:,} chars, {result['page_count']} pages")
        else:
            if not output_path.exists():
                failed.append(arxiv_id)

    log.info(f"\n✓ Parsed: {success} | Skipped (already done): {skipped} | Failed: {len(failed)}")
    if failed:
        log.warning(f"Failed IDs: {', '.join(failed[:10])}")

    # Update metadata with parse status
    parsed_ids = {f.stem for f in PARSED_DIR.glob("*.json")}
    for paper in metadata:
        paper["parsed"] = paper["arxiv_id"] in parsed_ids

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    log.info("Updated metadata.json with parse status.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PDF Text Extractor")
    parser.add_argument("--force", action="store_true", help="Re-parse already parsed files")
    parser.add_argument("--single", type=str, help="Parse single arXiv ID only")
    args = parser.parse_args()

    if args.single:
        if not METADATA_FILE.exists():
            log.error("Run arxiv_collector.py first.")
        else:
            with open(METADATA_FILE) as f:
                meta = {p["arxiv_id"]: p for p in json.load(f)}
            if args.single in meta:
                p = meta[args.single]
                result = parse_paper(args.single, p["title"], p["pdf_path"])
                if result:
                    log.info(f"Parsed: {result['char_count']:,} chars, {result['page_count']} pages")
            else:
                log.error(f"{args.single} not in metadata")
    else:
        parse_all(force=args.force)
