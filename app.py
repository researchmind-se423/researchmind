"""ResearchMind web interface (Streamlit).

Run:  .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""
import time

import streamlit as st

import config
import graph
import report
from agents.writer import all_chunks, paper_of
from state import ResearchState

st.set_page_config(page_title="ResearchMind", page_icon="📚", layout="wide")

STEPS = {  # node -> description of the step that runs next
    "planner": "Searching for papers…",
    "search": "Downloading PDFs and splitting them into sections…",
    "ingest": "Extracting information from the papers…",
    "reader": "Comparing methods…",
    "comparison": "Writing the summary…",
    "writer": "Verifying claims against their sources…",
    "critic": "Revising the summary…",
}
LABEL_UI = {"supported": ("✅", "Supported"), "partial": ("⚠️", "Partially supported"),
            "unsupported": ("❌", "Unsupported (removed from the summary)")}
LENGTHS = {"short": "Short (~300 words)", "medium": "Medium (~600 words)", "long": "Long (~1,000 words)"}
EXAMPLES = [
    "How is contrastive learning used for medical image segmentation with limited labels?",
    "What retrieval-augmented generation methods reduce hallucination in LLMs?",
    "How are graph neural networks applied to traffic forecasting?",
]


@st.cache_resource(show_spinner="Loading the embedding model…")
def cached_embedder():
    import rag
    return rag.Embedder()


def compiled_graph():
    """The graph is rebuilt on every run (cheap). If it were cached, Streamlit would keep the old
    classes after reloading modules on a code change, and state validation would break.
    The expensive embedding model is loaded once and handed to the fresh rag module."""
    import rag
    rag._EMBEDDER = cached_embedder()
    return graph.build_graph()


def run_pipeline(question: str) -> tuple[ResearchState, float]:
    start = time.time()
    values, seen_log = None, 0
    with st.status("Splitting the question into sub-queries…", expanded=True) as status:
        for mode, chunk in compiled_graph().stream(ResearchState(question=question),
                                                   stream_mode=["updates", "values"]):
            if mode == "values":
                values = chunk
                continue
            for node, update in chunk.items():
                log = (update or {}).get("log") or []
                for line in log[seen_log:]:
                    status.write(("⚠️ " if line.startswith("Warning") else "✔️ ") + line)
                seen_log = max(seen_log, len(log))
                if node in STEPS:
                    status.update(label=STEPS[node])
        elapsed = time.time() - start
        status.update(label=f"Done ({elapsed:.0f} s)", state="complete", expanded=False)
    return ResearchState(**values), elapsed


def show_summary(state: ResearchState, elapsed: float):
    counts = report.verification_counts(state)
    total = sum(counts.values())
    full_text = {c.paper_id for c in state.chunks if c.section != "abstract"}
    cols = st.columns(5)
    cols[0].metric("Papers", len(state.papers))
    cols[1].metric("Full text", f"{len(full_text)}/{len(state.papers)}")
    cols[2].metric("Supported claims", f"{counts['supported']}/{total}" if total else "-")
    cols[3].metric("Revisions", state.revision_count)
    cols[4].metric("Time", f"{elapsed:.0f} s")

    st.markdown(report.numbered_citations(state.final_summary, state.papers))
    if counts["partial"]:
        st.caption(f"⚠️ {counts['partial']} claims are only partially supported; see the Verification tab.")
    left, right = st.columns(2)
    left.download_button("Download report (.md)", report.to_markdown(state),
                         file_name="researchmind_report.md", mime="text/markdown")
    try:
        right.download_button("Download report (.pdf)", report.to_pdf(state),
                              file_name="researchmind_report.pdf", mime="application/pdf")
    except Exception as e:  # missing fpdf2, unusual characters etc.: the Markdown report still works
        right.caption(f"PDF export failed: {type(e).__name__}")


def show_papers(state: ResearchState):
    for n, p in enumerate(state.papers, 1):
        url = report.paper_url(p.paper_id)
        title = f"[{p.title}]({url})" if url else p.title
        st.markdown(f"**[{n}] {title}**")
        meta = [str(p.year or "n.d."), ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")]
        if p.citation_count is not None:
            meta.append(f"{p.citation_count} citations")
        meta.append(f"relevance {p.relevance:.2f}")
        meta.append(f"source: {p.source}")
        st.caption(" · ".join(m for m in meta if m))
        if p.pdf_url:
            st.markdown(f"[PDF]({p.pdf_url})")
        with st.expander("Abstract"):
            st.write(p.abstract or "No abstract.")


def show_comparison(state: ResearchState):
    if not state.comparison_table:
        st.info("No comparison table could be produced.")
        return
    st.markdown(report.numbered_citations(state.comparison_table, state.papers))


def show_verification(state: ResearchState):
    if not state.verdicts:
        st.info("No verification was run.")
        return
    st.caption("Each claim was checked only against the passages it cites.")
    texts = {c.chunk_id: c for c in all_chunks(state)}
    verdicts = {v.claim_id: v for v in state.verdicts}
    section = None
    for claim in state.claims:
        v = verdicts.get(claim.claim_id)
        if v is None:
            continue
        if claim.section and claim.section != section:
            section = claim.section
            st.markdown(f"#### {section}")
        icon, name = LABEL_UI[v.label]
        cites = " ".join(f"[{pid}]" for pid in dict.fromkeys(paper_of(cid) for cid in claim.chunk_ids))
        st.markdown(f"{icon} **{name}** — {report.numbered_citations(f'{claim.text} {cites}'.strip(), state.papers)}")
        if v.label != "supported" and v.reason:
            st.caption(f"Reason: {v.reason}")
        with st.expander(f"Source passages ({len(claim.chunk_ids)})"):
            for cid in claim.chunk_ids:
                c = texts.get(cid)
                st.markdown(f"`{cid}`" + (f" · {c.section}" if c else ""))
                st.write(c.text if c else "Passage not found.")


def show_infos(state: ResearchState):
    titles = {p.paper_id: p.title for p in state.papers}
    for info in state.infos:
        with st.expander(titles.get(info.paper_id, info.paper_id)):
            for field, label in (("problem", "Problem"), ("method", "Method"), ("dataset", "Dataset"),
                                 ("metrics", "Metrics"), ("key_findings", "Findings")):
                st.markdown(f"**{label}:** {getattr(info, field)}")
            st.caption("Evidence: " + (", ".join(info.evidence_chunk_ids) or "-"))


# ---------------------------------------------------------------- page
with st.sidebar:
    st.header("Settings")
    config.SUMMARY_LENGTH = st.radio("Summary length", list(LENGTHS), format_func=LENGTHS.get,
                                     index=list(LENGTHS).index(config.SUMMARY_LENGTH)
                                     if config.SUMMARY_LENGTH in LENGTHS else 1)
    config.MAX_PAPERS = st.slider("Number of papers", 3, 12, config.MAX_PAPERS)
    config.MAX_REVISIONS = st.slider("Maximum revisions", 0, 3, config.MAX_REVISIONS)
    st.caption(f"LLM: {config.LLM_PROVIDER} ({config.GEMINI_MODEL if config.LLM_PROVIDER == 'gemini' else config.GROQ_MODEL})")
    st.caption("Results are cached on disk; the same question runs much faster the second time.")

st.title("📚 ResearchMind")
st.write("Ask a research question: the agents find papers, read them, compare them and write a "
         "literature summary in which every claim is verified against its source.")

if not (config.GEMINI_API_KEY or config.GROQ_API_KEY):
    st.error("No LLM key found. Add `GEMINI_API_KEY` to the `.env` file and restart the app.")
    st.stop()

example = st.selectbox("Example questions", [""] + EXAMPLES, format_func=lambda s: s or "— pick one or write your own —")
with st.form("ask"):
    question = st.text_area("Research question", value=example, height=80)
    submitted = st.form_submit_button("Research", type="primary")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            state, elapsed = run_pipeline(question.strip())
            st.session_state["result"] = (state.model_dump(), elapsed)
        except Exception as e:  # LLM quota, network error etc.
            st.error(f"Run failed: {type(e).__name__}: {e}")

if "result" in st.session_state:
    data, elapsed = st.session_state["result"]
    state = ResearchState(**data)
    tabs = st.tabs(["Summary", "Papers", "Comparison", "Verification", "Paper details", "Log"])
    with tabs[0]:
        show_summary(state, elapsed)
    with tabs[1]:
        show_papers(state)
    with tabs[2]:
        show_comparison(state)
    with tabs[3]:
        show_verification(state)
    with tabs[4]:
        show_infos(state)
    with tabs[5]:
        st.code("\n".join(state.log), language=None)
