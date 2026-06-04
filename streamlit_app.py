
import streamlit as st
import traceback
import time
from datetime import datetime
import sys
from pathlib import Path

# =========================================================
# FIX IMPORTS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

# =========================================================
# BACKEND IMPORTS
# =========================================================

from agent.graph import run_agent
from agent.llm_client import call_llm
from agent.configs import ALL_CONFIGS, get_config

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Agentic Deep Research",
    page_icon="🧠",
    layout="wide"
)

# =========================================================
# WARMUP LLM
# =========================================================

@st.cache_resource
def warmup_llm():
    try:
        call_llm("Hello")
        return True
    except:
        return False

llm_ready = warmup_llm()

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

.block-container {
    padding-top: 2rem;
    max-width: 1400px;
}

.answer-box {
    background-color: #161B22;
    padding: 25px;
    border-radius: 14px;
    border-left: 5px solid #4F8BF9;
    margin-bottom: 20px;
    line-height: 1.8;
    font-size: 16px;
}

.trace-box {
    background-color: #1A1F2B;
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 10px;
}

.chunk-box {
    background-color: #111827;
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
}

.big-title {
    font-size: 40px;
    font-weight: 700;
}

.subtitle {
    color: #9CA3AF;
    margin-bottom: 25px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="big-title">🧠 Agentic Deep Research</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">LangGraph + Hybrid Retrieval + Reflection + Local LLM Research Agent</div>',
    unsafe_allow_html=True
)

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("⚙️ Settings")

    config_name = st.selectbox(
        "Research Mode",
        ALL_CONFIGS,
        index=0
    )

    cfg = get_config(config_name)

    st.divider()

    st.subheader("🧪 Components")

    st.write(f"Planner: {'✅' if cfg.use_planner else '❌'}")
    st.write(f"Reflection: {'✅' if cfg.use_reflector else '❌'}")
    st.write(f"Hybrid Retrieval: {'✅' if cfg.use_hybrid else '❌'}")
    st.write(f"Reranker: {'✅' if cfg.use_reranker else '❌'}")
    st.write(f"Citation Verification: {'✅' if cfg.use_citation_verifier else '❌'}")

    st.divider()

    st.subheader("🤖 Local LLM")

    if llm_ready:
        st.success("Ollama Connected")
    else:
        st.error("Ollama Not Running")

    st.write("Model: qwen2.5:3b")

    st.divider()

    st.subheader("📅 Session")

    st.write(datetime.now().strftime("%d %B %Y"))
    st.write(datetime.now().strftime("%I:%M %p"))

# =========================================================
# SESSION STATE
# =========================================================

if "question_input" not in st.session_state:
    st.session_state.question_input = ""

# =========================================================
# SUGGESTED QUESTIONS
# =========================================================

st.markdown("### Suggested Questions")

suggestions = [
    "What is overfitting in deep learning?",
    "Explain transformer architecture.",
    "What is retrieval augmented generation?",
    "How does RLHF work?",
]

cols = st.columns(4)

for i, q in enumerate(suggestions):

    if cols[i].button(q):

        st.session_state.question_input = q

# =========================================================
# MAIN LAYOUT
# =========================================================

left_col, right_col = st.columns([2.5, 1])

# =========================================================
# LEFT COLUMN
# =========================================================

with left_col:

    # =====================================================
    # FORM
    # =====================================================

    with st.form("research_form"):

        question = st.text_area(
            "🔍 Ask a Research Question",
            value=st.session_state.question_input,
            placeholder="Example: What is overfitting in deep learning?",
            height=130
        )

        submitted = st.form_submit_button(
            "🚀 Run Deep Research",
            use_container_width=True
        )

    # =====================================================
    # RUN RESEARCH
    # =====================================================

    if submitted:

        if not question.strip():

            st.warning("Please enter a research question.")
            st.stop()

        if not llm_ready:

            st.error("Ollama is not running.")
            st.stop()

        try:

            start_time = time.time()

            # =====================================================
            # LIVE STATUS
            # =====================================================

            status = st.empty()

            with st.spinner("🧠 Running deep research agent..."):

                status.info("📚 Retrieving relevant research papers...")
                time.sleep(0.4)

                status.info("🔍 Running hybrid retrieval...")
                time.sleep(0.4)

                status.info("🧠 Synthesizing grounded answer...")
                time.sleep(0.4)

                status.info("✅ Verifying citations...")
                time.sleep(0.4)

                # =====================================================
                # BACKEND CALL
                # =====================================================

                result = run_agent(
                    question=question,
                    config_name=config_name
                )

            status.success("✅ Research completed")

            # =====================================================
            # SAFE EXTRACTION
            # =====================================================

            answer = result.get(
                "answer",
                "No answer generated."
            )

            citations = result.get(
                "citations",
                []
            )

            sub_questions = result.get(
                "sub_questions",
                []
            )

            reflection_iterations = result.get(
                "reflection_iterations",
                0
            )

            retrieved_chunk_ids = result.get(
                "retrieved_chunk_ids",
                []
            )

            tool_calls = result.get(
                "tool_calls",
                0
            )

            latency = result.get(
                "latency_s",
                round(time.time() - start_time, 2)
            )

            faithfulness = result.get(
                "faithfulness",
                0.0
            )

            trace = result.get(
                "trace",
                []
            )

            # =====================================================
            # FINAL ANSWER
            # =====================================================

            st.divider()

            st.subheader("🧠 Research Answer")

            st.markdown(
                f"""
                <div class="answer-box">
                {answer}
                </div>
                """,
                unsafe_allow_html=True
            )

            # =====================================================
            # CITATIONS
            # =====================================================

            with st.expander("📚 Citations", expanded=True):

                if citations:

                    for cite in citations:

                        st.markdown(
                            f"""
                            <div class="chunk-box">
                            📄 {cite}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                else:

                    st.info("No citations generated.")

            # =====================================================
            # SUB QUESTIONS
            # =====================================================

            if sub_questions:

                with st.expander("🧩 Planner Output"):

                    for idx, sq in enumerate(sub_questions):

                        st.markdown(
                            f"""
                            <div class="trace-box">
                            <b>Sub-question {idx+1}</b><br><br>
                            {sq}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

            # =====================================================
            # RETRIEVED CHUNKS
            # =====================================================

            if retrieved_chunk_ids:

                with st.expander("📖 Retrieved Evidence"):

                    for idx, cid in enumerate(
                        retrieved_chunk_ids[:10]
                    ):

                        st.code(cid)

            # =====================================================
            # TRACE
            # =====================================================

            if trace:

                with st.expander("🔄 Agent Trace"):

                    for idx, item in enumerate(trace):

                        node_name = item.get(
                            "node",
                            "unknown"
                        )

                        st.markdown(
                            f"### Step {idx+1}: {node_name}"
                        )

                        st.json(item)

            st.success(
                f"Research completed in {latency}s"
            )

        except Exception:

            st.error("Backend execution failed.")

            st.code(traceback.format_exc())

# =========================================================
# RIGHT COLUMN
# =========================================================

with right_col:

    st.subheader("📊 Research Metrics")

    if "result" in locals():

        st.metric(
            "Latency",
            f"{latency}s"
        )

        st.metric(
            "Tool Calls",
            tool_calls
        )

        st.metric(
            "Reflection Loops",
            reflection_iterations
        )

        st.metric(
            "Faithfulness",
            round(faithfulness, 2)
        )

        st.metric(
            "Retrieved Chunks",
            len(retrieved_chunk_ids)
        )

        st.metric(
            "Citations",
            len(citations)
        )

    else:

        st.info("Run a research query.")

    st.divider()

    st.subheader("⚙️ Active Configuration")

    try:
        st.code(cfg.describe())
    except:
        st.write(config_name)

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Built with LangGraph + FAISS + BM25 + Ollama + Streamlit"
)

