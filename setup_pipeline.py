"""
setup_pipeline.py
-----------------
Convenience script that runs the full data pipeline in order.
Run this once after cloning to build the corpus and index.

Steps:
  1. Download papers from arXiv
  2. Parse PDFs
  3. Chunk documents
  4. Build retrieval index (embed + FAISS + BM25)

Usage:
  python setup_pipeline.py                    # Full pipeline
  python setup_pipeline.py --skip-download    # Skip PDF download (use existing)
  python setup_pipeline.py --dry-run          # Test API connection only
  python setup_pipeline.py --from-step 3      # Start from step 3 (chunking)
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def run_step(step_name: str, script: str, extra_args: list[str] = None):
    """Run a pipeline step as a subprocess."""
    cmd = [sys.executable, script] + (extra_args or [])
    log.info(f"\n{'='*60}")
    log.info(f"STEP: {step_name}")
    log.info(f"Command: {' '.join(cmd)}")
    log.info(f"{'='*60}\n")

    result = subprocess.run(cmd, cwd=str(BASE_DIR))
    if result.returncode != 0:
        log.error(f"Step '{step_name}' failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    log.info(f"✓ Step '{step_name}' complete\n")


def main():
    parser = argparse.ArgumentParser(description="Full pipeline setup")
    parser.add_argument("--dry-run", action="store_true", help="arXiv dry run only")
    parser.add_argument("--skip-download", action="store_true", help="Skip PDF download")
    parser.add_argument("--from-step", type=int, default=1, choices=[1, 2, 3, 4],
                        help="Start from step N (1=collect, 2=parse, 3=chunk, 4=index)")
    parser.add_argument("--max-papers", type=int, default=400, help="Max papers to collect")
    parser.add_argument("--force-index", action="store_true", help="Force rebuild index")
    args = parser.parse_args()

    steps = {
        1: ("arXiv Collection", "scraper/arxiv_collector.py"),
        2: ("PDF Parsing", "scraper/pdf_parser.py"),
        3: ("Document Chunking", "scraper/chunker.py"),
        4: ("Index Building", "retrieval/build_index.py"),
    }

    for step_num in range(args.from_step, 5):
        step_name, script = steps[step_num]

        extra = []
        if step_num == 1:
            if args.dry_run:
                extra.append("--dry-run")
            if args.skip_download:
                extra.append("--skip-download")
            extra += ["--max-papers", str(args.max_papers)]
        elif step_num == 4 and args.force_index:
            extra.append("--force")

        run_step(step_name, script, extra)

    log.info("\n" + "="*60)
    log.info("✓ ALL PIPELINE STEPS COMPLETE!")
    log.info("="*60)
    log.info("\nNext steps:")
    log.info("1. Copy .env.example to .env and add your GOOGLE_API_KEY")
    log.info("2. Test the agent:")
    log.info("   python agent/graph.py -q 'What is SWE-agent?' -c full_agent")
    log.info("3. Run evaluation:")
    log.info("   python evaluation/run_eval.py --config baseline_rag --limit 3")
    log.info("   python evaluation/run_eval.py --all-configs")
    log.info("4. Generate ablation table:")
    log.info("   python evaluation/ablation_table.py")


if __name__ == "__main__":
    main()
