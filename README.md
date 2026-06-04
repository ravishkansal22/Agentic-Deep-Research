# Agentic Deep Research System

## Project Overview

An end-to-end agentic research system built over ~300 arXiv papers (2024–2026) on LLM agents.
The system plans, retrieves evidence, reflects, synthesizes grounded answers with citations,
and verifies those citations. It supports ablation experiments across 7 configurations.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY (free at https://aistudio.google.com/app/apikey)
```

### 3. Build the corpus (one-time, ~60–90 minutes)

```bash
# Step 1: Download papers from arXiv (~300 papers)
python scraper/arxiv_collector.py

# Step 2: Parse PDFs and extract text
python scraper/pdf_parser.py

# Step 3: Chunk documents
python scraper/chunker.py

# Step 4: Build retrieval index (embed + FAISS + BM25)
python retrieval/build_index.py
```

### 4. Run a single question (smoke test)

```bash
python agent/graph.py --question "What is SWE-agent and what problem does it solve?" --config full_agent
```

### 5. Run full evaluation (all 7 configs × 30 questions)

```bash
python evaluation/run_eval.py --all-configs
```

### 6. Generate ablation table

```bash
python evaluation/ablation_table.py
```

---

## Project Structure

```
Research Intern/
├── .env                          # API keys (gitignored)
├── .env.example                  # Template
├── requirements.txt
├── README.md
│
├── data/
│   ├── papers/                   # Downloaded PDFs
│   ├── metadata.json             # arXiv metadata
│   ├── chunks.json               # Text chunks with provenance
│   └── faiss_index/              # FAISS index + BM25 pickle
│
├── eval/
│   ├── questions.jsonl           # 30 evaluation questions
│   └── SUBMISSION_FORMAT.md
│
├── predictions/
│   ├── full_agent.jsonl
│   ├── baseline_rag.jsonl
│   ├── no_planner.jsonl
│   ├── no_reflector.jsonl
│   ├── no_reranker.jsonl
│   ├── no_hybrid.jsonl
│   └── no_citation_verifier.jsonl
│
├── scraper/
│   ├── arxiv_collector.py        # arXiv API search + PDF download
│   ├── pdf_parser.py             # PyMuPDF text extraction
│   └── chunker.py                # Sliding-window chunker
│
├── retrieval/
│   ├── embedder.py               # BAAI/bge-small-en-v1.5
│   ├── faiss_store.py            # FAISS index
│   ├── bm25_store.py             # BM25 index
│   ├── hybrid_retriever.py       # RRF fusion
│   ├── reranker.py               # Cross-encoder reranker
│   └── build_index.py            # One-shot index builder
│
├── agent/
│   ├── configs.py                # Ablation feature flags
│   ├── planner.py                # Question decomposition
│   ├── retriever_node.py         # Retrieval orchestration
│   ├── reflector.py              # Evidence sufficiency judge
│   ├── synthesizer.py            # Grounded answer generation
│   ├── citation_verifier.py      # Citation verification
│   └── graph.py                  # LangGraph state machine
│
├── evaluation/
│   ├── run_eval.py               # Main evaluation runner
│   ├── metrics.py                # Citation precision/recall/latency
│   ├── llm_judge.py              # LLM-as-judge scoring
│   └── ablation_table.py         # Summary table generator
│
└── report/
    ├── report.md                 # Technical report
    └── figures/                  # Ablation charts
```

---

## Architecture

```
User Question
      ↓
  [Planner] — decomposes into 3–5 sub-questions
      ↓
  [Retriever] — hybrid BM25 + FAISS → reranker → top-5 chunks per sub-question
      ↓
  [Reflector] — "Is evidence sufficient?" → YES/NO + gap query
      ↓ (if NO, loop back to retriever with refined query, max 3 iterations)
  [Synthesizer] — grounded answer with inline [arXiv:XXXX] citations
      ↓
  [Citation Verifier] — removes unsupported claims
      ↓
  Final Answer
```

---

## Ablation Configurations

| Config | Planner | Reflector | Hybrid Retrieval | Reranker | Citation Verifier |
|--------|---------|-----------|-----------------|----------|-------------------|
| full_agent | ✓ | ✓ | ✓ | ✓ | ✓ |
| no_planner | ✗ | ✓ | ✓ | ✓ | ✓ |
| no_reflector | ✓ | ✗ | ✓ | ✓ | ✓ |
| no_reranker | ✓ | ✓ | ✓ | ✗ | ✓ |
| no_hybrid | ✓ | ✓ | ✗ (FAISS only) | ✓ | ✓ |
| no_citation_verifier | ✓ | ✓ | ✓ | ✓ | ✗ |
| baseline_rag | ✗ | ✗ | ✗ (FAISS only) | ✗ | ✗ |

---

## LLM Backend

- **Primary**: Google Gemini 2.0 Flash (free tier, 15 RPM)
- **Fallback**: Gemini 1.5 Flash
- **Local option**: Ollama (set `OLLAMA_BASE_URL` in `.env`)

---

## Evaluation Metrics

- **Answer Accuracy**: LLM-as-judge (1–5 scale)
- **Faithfulness**: fraction of claims supported by retrieved context
- **Citation Precision**: fraction of cited IDs that are in retrieved chunks
- **Citation Recall**: fraction of relevant IDs that are cited
- **Latency**: wall-clock time per question (seconds)
- **Tool Calls**: number of retrieval calls per question
