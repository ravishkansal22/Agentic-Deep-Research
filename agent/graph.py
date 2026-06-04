"""
graph.py
--------
LangGraph StateGraph wiring all agent nodes:
  START → planner → retriever → reflector → [loop|synthesizer] → verifier → END

Supports all 7 ablation configurations via AgentConfig flags.

Usage (CLI):
  python agent/graph.py --question "What is SWE-agent?" --config full_agent

Usage (Python):
  from agent.graph import run_agent
  result = run_agent("What is SWE-agent?", config_name="full_agent")
"""

import json
import logging
import time
import argparse
from typing import TypedDict, Annotated, Optional
from pathlib import Path

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END

from agent.configs import get_config, AgentConfig

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Agent State ───────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    # Input
    question: str
    config_name: str

    # Planner output
    sub_questions: list[str]

    # Retrieval
    all_chunks: list[dict]
    retrieved_chunk_ids: list[str]

    # Reflection
    reflection_iterations: int
    reflection_sufficient: bool
    last_gap_query: str

    # Synthesis
    answer: str
    cited_ids: list[str]

    # Verification
    verified_ids: list[str]
    unsupported_ids: list[str]
    faithfulness: float
    final_answer: str

    # Telemetry
    tool_calls: int
    start_time: float
    trace: list[dict]  # agent trace for demo UI


# ── Node implementations ──────────────────────────────────────────────────────

def node_planner(state: AgentState) -> AgentState:
    """Decompose question into sub-questions."""
    cfg = get_config(state["config_name"])
    question = state["question"]

    state.setdefault("trace", [])
    state["trace"].append({"node": "planner", "input": question})

    if cfg.use_planner:
        from agent.planner import plan_sub_questions
        sub_questions = plan_sub_questions(question)
    else:
        # No planner: use original question directly
        sub_questions = [question]
        log.info(f"[no_planner] Using original question directly")

    state["sub_questions"] = sub_questions
    state["trace"][-1]["output"] = sub_questions
    log.info(f"Sub-questions: {sub_questions}")
    return state


def node_retriever(state: AgentState) -> AgentState:
    """Retrieve chunks for current sub-questions (or gap query on reflection loop)."""
    cfg = get_config(state["config_name"])
    state.setdefault("all_chunks", [])
    state.setdefault("retrieved_chunk_ids", [])
    state.setdefault("tool_calls", 0)
    state.setdefault("trace", [])

    existing_ids = set(state["retrieved_chunk_ids"])

    # On reflection loop: use gap query
    gap_query = state.get("last_gap_query", "")
    if state.get("reflection_iterations", 0) > 0 and gap_query:
        queries = [gap_query]
        log.info(f"[Reflection loop {state['reflection_iterations']}] Gap query: '{gap_query[:80]}'")
    else:
        queries = state["sub_questions"]

    state["trace"].append({"node": "retriever", "queries": queries})

    from agent.retriever_node import retrieve_for_sub_questions
    new_chunks, calls = retrieve_for_sub_questions(queries, cfg)

    # Add only new chunks
    added = 0
    for chunk in new_chunks:
        if chunk["chunk_id"] not in existing_ids:
            state["all_chunks"].append(chunk)
            state["retrieved_chunk_ids"].append(chunk["chunk_id"])
            existing_ids.add(chunk["chunk_id"])
            added += 1

    state["tool_calls"] = state.get("tool_calls", 0) + calls
    state["trace"][-1]["chunks_added"] = added
    log.info(f"Retriever: added {added} new chunks (total={len(state['all_chunks'])})")
    return state


def node_reflector(state: AgentState) -> AgentState:
    """Assess evidence sufficiency and decide whether to continue or synthesize."""
    cfg = get_config(state["config_name"])
    state.setdefault("reflection_iterations", 0)
    state.setdefault("trace", [])

    if not cfg.use_reflector:
        state["reflection_sufficient"] = True
        state["last_gap_query"] = ""
        return state

    from agent.reflector import reflect
    result = reflect(state["question"], state["all_chunks"])

    state["reflection_sufficient"] = result.sufficient
    state["last_gap_query"] = result.gap_query
    state["trace"].append({
        "node": "reflector",
        "sufficient": result.sufficient,
        "confidence": result.confidence,
        "reasoning": result.reasoning,
        "gap_query": result.gap_query,
    })

    if not result.sufficient:
        state["reflection_iterations"] = state.get("reflection_iterations", 0) + 1

    return state


def should_loop_or_synthesize(state: AgentState) -> str:
    """Edge function: decide whether to loop back to retriever or proceed to synthesis."""
    cfg = get_config(state["config_name"])
    sufficient = state.get("reflection_sufficient", True)
    iterations = state.get("reflection_iterations", 0)

    if not sufficient and iterations < cfg.max_reflection_iters:
        log.info(f"Reflection loop {iterations}/{cfg.max_reflection_iters}: retrieving more evidence")
        return "retriever"
    else:
        if iterations >= cfg.max_reflection_iters:
            log.info(f"Max reflection iterations reached ({cfg.max_reflection_iters}). Proceeding to synthesis.")
        return "synthesizer"


def node_synthesizer(state: AgentState) -> AgentState:
    """Generate grounded answer from retrieved evidence."""
    state.setdefault("trace", [])
    from agent.synthesizer import synthesize

    answer, cited_ids = synthesize(state["question"], state["all_chunks"])
    state["answer"] = answer
    state["cited_ids"] = cited_ids
    state["trace"].append({
        "node": "synthesizer",
        "answer_length": len(answer),
        "cited_ids": cited_ids,
    })
    return state


def node_verifier(state: AgentState) -> AgentState:
    """Verify citations and clean the answer."""
    cfg = get_config(state["config_name"])
    state.setdefault("trace", [])

    if not cfg.use_citation_verifier:
        # Skip verification: accept answer as-is
        state["final_answer"] = state["answer"]
        state["verified_ids"] = state["cited_ids"]
        state["unsupported_ids"] = []
        state["faithfulness"] = 1.0
        return state

    from agent.citation_verifier import verify_citations
    result = verify_citations(state["answer"], state["all_chunks"])

    state["verified_ids"] = result.verified_ids
    state["unsupported_ids"] = result.unsupported_ids
    state["faithfulness"] = result.faithfulness
    state["final_answer"] = result.cleaned_answer
    state["trace"].append({
        "node": "verifier",
        "verified": result.verified_ids,
        "unsupported": result.unsupported_ids,
        "faithfulness": result.faithfulness,
        "issues": result.issues,
    })
    return state


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Construct the LangGraph StateGraph."""
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("planner", node_planner)
    graph.add_node("retriever", node_retriever)
    graph.add_node("reflector", node_reflector)
    graph.add_node("synthesizer", node_synthesizer)
    graph.add_node("verifier", node_verifier)

    # Add edges
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "reflector")
    graph.add_conditional_edges(
        "reflector",
        should_loop_or_synthesize,
        {"retriever": "retriever", "synthesizer": "synthesizer"},
    )
    graph.add_edge("synthesizer", "verifier")
    graph.add_edge("verifier", END)

    return graph.compile()


# ── Public API ────────────────────────────────────────────────────────────────

def run_agent(question: str, config_name: str = "full_agent") -> dict:
    """
    Run the agent on a question with the specified config.

    Returns dict with: answer, citations, latency_s, tool_calls, trace, etc.
    """
    cfg = get_config(config_name)
    log.info(f"\n{'='*60}")
    log.info(f"Question: {question[:100]}")
    log.info(f"Config: {config_name} [{cfg.describe()}]")
    log.info(f"{'='*60}")

    start_time = time.time()

    # Initialize state
    initial_state: AgentState = {
        "question": question,
        "config_name": config_name,
        "sub_questions": [],
        "all_chunks": [],
        "retrieved_chunk_ids": [],
        "reflection_iterations": 0,
        "reflection_sufficient": False,
        "last_gap_query": "",
        "answer": "",
        "cited_ids": [],
        "verified_ids": [],
        "unsupported_ids": [],
        "faithfulness": 1.0,
        "final_answer": "",
        "tool_calls": 0,
        "start_time": start_time,
        "trace": [],
    }

    graph = build_graph()
    final_state = graph.invoke(initial_state)

    latency = time.time() - start_time

    return {
        "question": question,
        "config": config_name,
        "answer": final_state.get("final_answer") or final_state.get("answer", ""),
        "citations": final_state.get("verified_ids") or final_state.get("cited_ids", []),
        "sub_questions": final_state.get("sub_questions", []),
        "reflection_iterations": final_state.get("reflection_iterations", 0),
        "faithfulness": final_state.get("faithfulness", 1.0),
        "retrieved_chunk_ids": final_state.get("retrieved_chunk_ids", []),
        "tool_calls": final_state.get("tool_calls", 0),
        "latency_s": round(latency, 2),
        "trace": final_state.get("trace", []),
    }


# ── CLI entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Agentic Deep Research system")
    parser.add_argument("--question", "-q", required=True, help="Research question to answer")
    parser.add_argument("--config", "-c", default="full_agent", help="Agent configuration name")
    parser.add_argument("--output", "-o", help="Save result as JSON to this file")
    args = parser.parse_args()

    result = run_agent(args.question, config_name=args.config)

    print("\n" + "="*60)
    print("FINAL ANSWER")
    print("="*60)
    print(result["answer"])
    print("\n" + "="*60)
    print(f"Citations: {', '.join(result['citations'])}")
    print(f"Tool calls: {result['tool_calls']}")
    print(f"Latency: {result['latency_s']}s")
    print(f"Reflection loops: {result['reflection_iterations']}")
    print(f"Faithfulness: {result['faithfulness']:.2f}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nResult saved to {args.output}")
