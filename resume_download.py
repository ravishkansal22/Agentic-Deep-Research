"""
resume_download.py
------------------
Resume downloading PDFs that are missing from disk.
Skips papers already downloaded. Adds longer backoff on 429 errors.
Saves pdf_paths to metadata after each successful download.
"""

import json
import time
import logging
import requests
from pathlib import Path
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
METADATA_FILE = DATA_DIR / "metadata.json"
FAILED_FILE = DATA_DIR / "failed_downloads.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DOWNLOAD_DELAY = 5.0     
BACKOFF_ON_429 = 60.0      
MAX_RETRIES = 3


def download_pdf(arxiv_id: str) -> str | None:
    """Download a single PDF. Returns path or None."""
    pdf_path = PAPERS_DIR / f"{arxiv_id}.pdf"
    if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
        return str(pdf_path)

    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, timeout=90, stream=True)
            if resp.status_code == 429:
                wait = BACKOFF_ON_429 * (attempt + 1)
                log.warning(f"  429 rate limit on {arxiv_id}. Waiting {wait:.0f}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            with open(pdf_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=16384):
                    f.write(chunk)
            size_kb = pdf_path.stat().st_size // 1024
            if size_kb < 10:
                pdf_path.unlink()
                return None
            log.debug(f"  ✓ {arxiv_id}.pdf ({size_kb} KB)")
            return str(pdf_path)
        except Exception as e:
            log.warning(f"  Attempt {attempt+1}/{MAX_RETRIES} failed for {arxiv_id}: {type(e).__name__}: {str(e)[:80]}")
            time.sleep(10 * (attempt + 1))

    return None


def main():
    meta = json.load(open(METADATA_FILE, encoding="utf-8"))
    log.info(f"Total papers in metadata: {len(meta)}")

    # Find papers without valid PDFs
    missing = [p for p in meta if not p.get("pdf_path") or
               not Path(p["pdf_path"]).exists() or
               Path(p["pdf_path"]).stat().st_size < 10_000]

    log.info(f"Papers with PDFs already: {len(meta) - len(missing)}")
    log.info(f"Papers to download: {len(missing)}")

    if not missing:
        log.info("All PDFs already downloaded!")
        return

    failed = []
    for paper in tqdm(missing, desc="Downloading PDFs"):
        arxiv_id = paper["arxiv_id"]
        pdf_path = download_pdf(arxiv_id)
        if pdf_path:
            paper["pdf_path"] = pdf_path
        else:
            failed.append(arxiv_id)
        time.sleep(DOWNLOAD_DELAY)

    # Save updated metadata
    json.dump(meta, open(METADATA_FILE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    total_with_pdf = sum(1 for p in meta if p.get("pdf_path"))
    log.info(f"\n✓ Download complete: {total_with_pdf}/{len(meta)} papers have PDFs")
    if failed:
        log.warning(f"Failed ({len(failed)}): {', '.join(failed[:15])}")
        json.dump(failed, open(FAILED_FILE, "w"), indent=2)
        log.info(f"Failed IDs saved to {FAILED_FILE}")


if __name__ == "__main__":
    main()
