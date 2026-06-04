"""
build_index.py
--------------
One-shot script to build the full retrieval index.
Run this once after scraping and parsing.

Steps:
  1. Load chunks.json
  2. Embed all chunks (BAAI/bge-small-en-v1.5)
  3. Build FAISS index
  4. Build BM25 index
"""

import json
import logging
import argparse
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_FILE = DATA_DIR / "chunks.json"


def main(force: bool = False):
    # ── Step 0: Verify chunks exist ──────────────────────────────────────────
    if not CHUNKS_FILE.exists():
        log.error(f"chunks.json not found at {CHUNKS_FILE}")
        log.error("Run: python scraper/chunker.py")
        return

    log.info(f"Loading chunks from {CHUNKS_FILE}...")
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    log.info(f"Total chunks: {len(chunks):,}")

    # ── Step 1: Embed chunks ──────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STEP 1: Generating embeddings")
    log.info("=" * 60)
    from retrieval.embedder import embed_chunks
    embeddings, chunk_ids = embed_chunks(force=force)

    # ── Step 2: Build FAISS ───────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STEP 2: Building FAISS index")
    log.info("=" * 60)
    from retrieval.faiss_store import FAISSStore
    faiss_store = FAISSStore()
    faiss_store.build(embeddings, chunk_ids, chunks, force=force)

    # ── Step 3: Build BM25 ────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STEP 3: Building BM25 index")
    log.info("=" * 60)
    from retrieval.bm25_store import BM25Store
    bm25_store = BM25Store()
    bm25_store.build(chunks, force=force)

    # ── Done ──────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("✓ Index build complete!")
    log.info(f"  Chunks:         {len(chunks):,}")
    log.info(f"  Embeddings:     {embeddings.shape}")
    log.info(f"  FAISS index:    {DATA_DIR}/faiss_index/index.faiss")
    log.info(f"  BM25 index:     {DATA_DIR}/faiss_index/bm25.pkl")
    log.info("\nNext step:")
    log.info("  python agent/graph.py --question 'What is SWE-agent?' --config full_agent")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build retrieval index")
    parser.add_argument("--force", action="store_true", help="Rebuild even if index exists")
    args = parser.parse_args()
    main(force=args.force)
