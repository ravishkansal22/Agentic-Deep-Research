"""
arxiv_collector.py
------------------
Downloads arXiv papers relevant to LLM agents (2024-2026).
Strategy:
  1. Direct ID lookup for papers named in eval questions (guaranteed hits)
  2. Keyword searches across 15 targeted queries
  3. Deduplication + metadata save
  4. PDF download with 3s delay (arXiv rate limit)
"""

import os
import json
import time
import re
import logging
import argparse
import requests
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# ── Setup ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
METADATA_FILE = DATA_DIR / "metadata.json"

DATA_DIR.mkdir(exist_ok=True)
PAPERS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ARXIV_API = "http://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{arxiv_id}.pdf"
DOWNLOAD_DELAY = 3.5  # seconds between PDF downloads


# ── Priority papers (direct arXiv ID lookups) ────────────────────────────────
PRIORITY_IDS = [
    # Memory (VERIFIED IDs)
    "2504.19413",  # Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory
    "2502.12110",  # A-MEM: Agentic Memory for LLM Agents
    # SWE / Code agents (VERIFIED)
    "2405.15793",  # SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering
    "2407.16741",  # OpenHands: An Open Platform for AI Software Developers as Generalist Agents
    "2511.03690",  # OpenHands SDK (event-driven architecture details)
    # GUI / Computer-use agents (VERIFIED)
    "2501.12326",  # UI-TARS: Pioneering Automated GUI Interaction with Native Agents
    "2509.02544",  # UI-TARS-2: Multi-Turn Reinforcement Learning for GUI Agents
    "2404.07972",  # OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks
    "2407.18901",  # AppWorld: A Controllable World of Apps and People
    # Benchmarks / Evaluation (VERIFIED)
    "2406.12045",  # τ-bench: Tool-Agent-User Interaction Benchmark (pass^k metric)
    "2507.19132",  # OS-MAP: Computer-Using Agent Taxonomy (two-axis benchmark)
    # Foundation papers (VERIFIED)
    "2210.03629",  # ReAct: Synergizing Reasoning and Acting in Language Models
    "2303.11366",  # Reflexion: Language Agents with Verbal Reinforcement Learning
    "2310.11511",  # Self-RAG: Learning to Retrieve, Generate, and Critique
    # Surveys (ALL VERIFIED)
    "2506.18096",  # Deep Research Agents: A Systematic Examination And Roadmap
    "2508.12752",  # Deep Research: A Survey of Autonomous Research Agents
    "2501.09136",  # Agentic RAG: A Survey on Agentic Retrieval-Augmented Generation
    "2502.09015",  # Agentic RAG (second complementary survey)
    "2505.02279",  # Agent Interoperability Protocols: MCP/A2A/ACP/ANP
    "2501.06322",  # Multi-Agent Collaboration Mechanisms: A Survey of LLMs
    # Multi-agent (VERIFIED)
    "2511.07784",  # Can LLM Agents Really Debate? (controlled study, NeurIPS 2025)
    "2505.19591",  # Multi-Agent Collaboration via Evolving Orchestration (NeurIPS 2025)
    "2402.01680",  # Large Language Model based Multi-Agents: A Survey
    # Deep research reproducibility (VERIFIED)
    "2512.13059",  # An Open and Reproducible Deep Research Agent (NeurIPS 2025 winner)
    "2506.18959",  # From Web Search Towards Agentic Deep Research
    # Additional key papers
    "2309.07864",  # AgentBench: Evaluating LLMs as Agents
    "2406.05804",  # AgentGym
    "2402.18679",  # WorkArena: Tool-Use Benchmark
    "2407.01502",  # Spider2-V: GUI + Code Agent Benchmark
    "2406.01014",  # AGENTLESS: Code Agent Without Agent Framework
    "2404.11584",  # MemGPT: Towards LLMs as Operating Systems
    "2503.04723",  # Multi-Turn Multi-Agent Orchestration
    "2402.14672",  # AgentLite: Lightweight LLM Agent Framework
    "2312.17294",  # Self-Collaboration: Multi-Agent for Complex Tasks
    "2410.02748",  # Agentic RAG: Turning AI Applications Into Agents
    "2405.14751",  # SWE-bench Verified
    "2504.02828",  # From RAG to Agentic RAG
    "2406.16876",  # Multi-agent coordination survey
]

# ── Keyword search queries ────────────────────────────────────────────────────
SEARCH_QUERIES = [
    # LLM Agents - broad
    ("LLM agents reasoning planning 2024", "cs.AI+cs.CL", 40),
    # Agentic RAG
    ("agentic RAG retrieval augmented generation agent", "cs.CL+cs.AI", 30),
    ("hybrid retrieval BM25 dense reranking agent", "cs.CL+cs.IR", 25),
    # Memory systems
    ("LLM agent memory long-term episodic working", "cs.AI+cs.CL", 30),
    ("memory management language model agent vector graph", "cs.AI", 25),
    # Tool use
    ("tool use tool-augmented LLM agent function calling", "cs.CL+cs.AI", 30),
    # Multi-agent
    ("multi-agent LLM collaboration orchestration debate", "cs.AI+cs.CL", 35),
    ("multi-agent systems LLM benchmark evaluation", "cs.AI", 25),
    # Computer use / GUI agents
    ("GUI agent computer use desktop web browser automation", "cs.AI+cs.CL", 30),
    ("computer use agent screen understanding grounding", "cs.AI+cs.CV", 25),
    # Code agents
    ("code agent software engineering SWE benchmark", "cs.SE+cs.AI", 30),
    ("autonomous coding agent repository-level", "cs.SE+cs.CL", 20),
    # Reflection / self-critique
    ("reflection self-critique self-improvement LLM agent", "cs.CL+cs.AI", 25),
    ("iterative refinement feedback LLM reasoning", "cs.CL", 20),
    # Deep research agents
    ("deep research agent autonomous web search synthesis", "cs.CL+cs.AI", 25),
    # Benchmarks
    ("agent benchmark evaluation LLM 2024 2025", "cs.AI+cs.CL", 30),
    # Interoperability
    ("agent protocol interoperability MCP tool API", "cs.AI+cs.SE", 20),
]


# ── arXiv API helpers ─────────────────────────────────────────────────────────
def _parse_arxiv_entry(entry, ns):
    """Extract metadata from a single arXiv API entry element."""
    def get(tag, default=""):
        el = entry.find(f"{{http://www.w3.org/2005/Atom}}{tag}")
        return el.text.strip() if el is not None and el.text else default

    arxiv_id_raw = get("id")
    # Extract clean ID: https://arxiv.org/abs/2404.14219v2 → 2404.14219
    match = re.search(r"abs/(\d{4}\.\d{4,5})", arxiv_id_raw)
    arxiv_id = match.group(1) if match else arxiv_id_raw.split("/")[-1].split("v")[0]

    authors = [
        a.find("{http://www.w3.org/2005/Atom}name").text.strip()
        for a in entry.findall("{http://www.w3.org/2005/Atom}author")
        if a.find("{http://www.w3.org/2005/Atom}name") is not None
    ]

    categories = [
        c.get("term", "")
        for c in entry.findall("{http://arxiv.org/schemas/atom}primary_category")
    ] + [
        c.get("term", "")
        for c in entry.findall("{http://arxiv.org/schemas/atom}category")
    ]

    return {
        "arxiv_id": arxiv_id,
        "title": get("title").replace("\n", " ").replace("  ", " "),
        "abstract": get("summary").replace("\n", " ").replace("  ", " "),
        "authors": authors[:10],  # cap at 10
        "published": get("published")[:10],
        "updated": get("updated")[:10],
        "categories": list(set(filter(None, categories))),
        "pdf_path": None,
        "parsed": False,
    }


def fetch_by_ids(ids: list[str]) -> list[dict]:
    """Fetch metadata for specific arXiv IDs."""
    results = []
    # Batch in groups of 20 to avoid URL length issues
    for i in range(0, len(ids), 20):
        batch = ids[i : i + 20]
        id_str = ",".join(batch)
        params = {"id_list": id_str, "max_results": len(batch)}
        try:
            resp = requests.get(ARXIV_API, params=params, timeout=30)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            entries = root.findall("{http://www.w3.org/2005/Atom}entry")
            for entry in entries:
                results.append(_parse_arxiv_entry(entry, ns))
            log.info(f"  Fetched {len(entries)} priority papers (batch {i//20+1})")
        except Exception as e:
            log.error(f"  Error fetching IDs batch: {e}")
        time.sleep(1)
    return results


def search_arxiv(query: str, categories: str, max_results: int) -> list[dict]:
    """Search arXiv with a query string and return metadata list."""
    # Build category filter
    cat_parts = [f"cat:{c.strip()}" for c in categories.split("+")]
    cat_filter = "+OR+".join(cat_parts)
    search_query = f"({query})+AND+({cat_filter})"

    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    try:
        resp = requests.get(ARXIV_API, params=params, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("{http://www.w3.org/2005/Atom}entry")
        return [_parse_arxiv_entry(e, ns) for e in entries]
    except Exception as e:
        log.error(f"  Search error for '{query}': {e}")
        return []


def filter_by_date(papers: list[dict], start_year: int = 2024) -> list[dict]:
    """Keep only papers published from start_year onwards."""
    filtered = []
    for p in papers:
        try:
            year = int(p["published"][:4])
            if year >= start_year:
                filtered.append(p)
        except Exception:
            filtered.append(p)  # keep if date is unparseable
    return filtered


# ── PDF downloader ────────────────────────────────────────────────────────────
def download_pdf(arxiv_id: str, papers_dir: Path) -> str | None:
    """Download PDF for an arXiv paper. Returns local path or None."""
    pdf_path = papers_dir / f"{arxiv_id}.pdf"
    if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
        return str(pdf_path)  # already downloaded

    url = ARXIV_PDF.format(arxiv_id=arxiv_id)
    try:
        resp = requests.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        with open(pdf_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        size_kb = pdf_path.stat().st_size // 1024
        log.debug(f"  Downloaded {arxiv_id}.pdf ({size_kb} KB)")
        return str(pdf_path)
    except Exception as e:
        log.warning(f"  Failed to download {arxiv_id}: {e}")
        if pdf_path.exists():
            pdf_path.unlink()
        return None


# ── Main collection pipeline ──────────────────────────────────────────────────
def collect(dry_run: bool = False, skip_download: bool = False, max_search: int = 400):
    log.info("=" * 60)
    log.info("PHASE 1: Fetching priority papers by arXiv ID")
    log.info("=" * 60)

    all_papers: dict[str, dict] = {}  # arxiv_id → metadata

    # Step 1: Priority IDs
    priority_papers = fetch_by_ids(PRIORITY_IDS)
    for p in priority_papers:
        all_papers[p["arxiv_id"]] = p
    log.info(f"Priority papers fetched: {len(all_papers)}")

    # Step 2: Keyword searches
    log.info("\nPHASE 2: Keyword searches")
    for query, cats, n in tqdm(SEARCH_QUERIES, desc="Searches"):
        results = search_arxiv(query, cats, n)
        results = filter_by_date(results, start_year=2024)
        new = 0
        for p in results:
            if p["arxiv_id"] not in all_papers:
                all_papers[p["arxiv_id"]] = p
                new += 1
        log.info(f"  '{query[:50]}...' → {len(results)} results, {new} new")
        time.sleep(1.5)
        if len(all_papers) >= max_search:
            log.info(f"  Reached max_search limit ({max_search}), stopping.")
            break

    log.info(f"\nTotal unique papers collected: {len(all_papers)}")

    if dry_run:
        log.info("[DRY RUN] Skipping PDF downloads and metadata save.")
        for pid, p in list(all_papers.items())[:5]:
            log.info(f"  {pid}: {p['title'][:70]}")
        return

    # Step 3: Save metadata
    metadata_list = list(all_papers.values())
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, indent=2, ensure_ascii=False)
    log.info(f"Metadata saved to {METADATA_FILE}")

    if skip_download:
        log.info("Skipping PDF downloads (--skip-download flag set).")
        return

    # Step 4: Download PDFs
    log.info(f"\nPHASE 3: Downloading PDFs ({len(metadata_list)} papers)")
    log.info(f"Using {DOWNLOAD_DELAY}s delay between downloads.")

    success = 0
    failed = []

    for paper in tqdm(metadata_list, desc="Downloading PDFs"):
        arxiv_id = paper["arxiv_id"]
        pdf_path = download_pdf(arxiv_id, PAPERS_DIR)
        if pdf_path:
            paper["pdf_path"] = pdf_path
            success += 1
        else:
            failed.append(arxiv_id)
        time.sleep(DOWNLOAD_DELAY)

    # Save updated metadata with pdf_paths
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, indent=2, ensure_ascii=False)

    log.info(f"\n✓ Downloaded: {success}/{len(metadata_list)} PDFs")
    if failed:
        log.warning(f"✗ Failed ({len(failed)}): {', '.join(failed[:10])}")

    # Save failed list for retry
    if failed:
        failed_path = DATA_DIR / "failed_downloads.json"
        with open(failed_path, "w") as f:
            json.dump(failed, f)
        log.info(f"Failed IDs saved to {failed_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="arXiv Paper Collector")
    parser.add_argument("--dry-run", action="store_true", help="Fetch metadata only, no downloads")
    parser.add_argument("--skip-download", action="store_true", help="Save metadata but skip PDF downloads")
    parser.add_argument("--max-papers", type=int, default=400, help="Max papers to collect")
    parser.add_argument("--retry-failed", action="store_true", help="Retry previously failed downloads")
    args = parser.parse_args()

    if args.retry_failed:
        failed_path = DATA_DIR / "failed_downloads.json"
        if failed_path.exists():
            with open(failed_path) as f:
                failed_ids = json.load(f)
            log.info(f"Retrying {len(failed_ids)} failed downloads...")
            metadata = json.load(open(METADATA_FILE))
            meta_map = {p["arxiv_id"]: p for p in metadata}
            for arxiv_id in tqdm(failed_ids, desc="Retrying"):
                pdf_path = download_pdf(arxiv_id, PAPERS_DIR)
                if pdf_path and arxiv_id in meta_map:
                    meta_map[arxiv_id]["pdf_path"] = pdf_path
                time.sleep(DOWNLOAD_DELAY)
            with open(METADATA_FILE, "w", encoding="utf-8") as f:
                json.dump(list(meta_map.values()), f, indent=2)
            log.info("Retry complete.")
    else:
        collect(
            dry_run=args.dry_run,
            skip_download=args.skip_download,
            max_search=args.max_papers,
        )
