"""The Research page: ask a question, watch the agents, read the verified report."""
import time
from datetime import datetime
from html import escape

import streamlit as st

import config
import graph
import history
import report
from agents.writer import all_chunks, paper_of
from state import ResearchState
from ui import components as c

LENGTHS = {"short": "Short · ~300", "medium": "Medium · ~600", "long": "Long · ~1,000"}
EXAMPLES = [
    "How is contrastive learning used for medical image segmentation with limited labels?",
    "What retrieval-augmented generation methods reduce hallucination in LLMs?",
    "How are graph neural networks applied to traffic forecasting?",
]
ORDER = [node for node, _, _ in c.AGENTS]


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


# ---------------------------------------------------------------- running

def run_pipeline(question: str, box) -> tuple[ResearchState, float, dict]:
    """Runs the graph and redraws the pipeline card after every agent."""
    agents = c.new_agents()
    agents["planner"]["status"] = "running"
    start = last = time.time()
    box.markdown(c.pipeline_html(agents, 0, False), unsafe_allow_html=True)
    values, seen = None, 0
    for mode, chunk in compiled_graph().stream(ResearchState(question=question), stream_mode=["updates", "values"]):
        if mode == "values":
            values = chunk
            continue
        now = time.time()
        for node, update in chunk.items():
            log = (update or {}).get("log") or []
            a = agents[node]
            a["lines"] += log[seen:]
            seen = max(seen, len(log))
            a["seconds"] += now - last
            a["status"] = "done"
            if node == "critic" and not (update or {}).get("final_summary"):
                agents["writer"]["status"] = "running"  # sent back for revision
            elif node != "critic":
                agents[ORDER[ORDER.index(node) + 1]]["status"] = "running"
        last = now
        box.markdown(c.pipeline_html(agents, now - start, False), unsafe_allow_html=True)
    elapsed = time.time() - start
    box.markdown(c.pipeline_html(agents, elapsed, True), unsafe_allow_html=True)
    return ResearchState(**values), elapsed, agents


# ---------------------------------------------------------------- result views

def show_metrics(state: ResearchState, elapsed: float):
    counts = report.verification_counts(state)
    total = sum(counts.values())
    full_text = {ch.paper_id for ch in state.chunks if ch.section != "abstract"}
    passages = sum(1 for _ in state.chunks)
    found = next((l for l in state.log if l.startswith("Search:")), "")
    n_found = found.split(" results")[0].split()[-1] if " results" in found else str(len(state.papers))
    pct = f"{100 * counts['supported'] / total:.0f}% fully supported" if total else "not verified"
    st.markdown(c.metrics_html([
        ("⌕", "#8B7CF6", "Papers found", n_found, f"{len(state.papers)} selected"),
        ("▤", "#4EA8F5", "Full text", f"{len(full_text)}/{len(state.papers)}", f"{passages} passages"),
        ("✓", "#3DD68C", "Supported claims", f"{counts['supported']}/{total}" if total else "-", pct),
        ("↻", "#F5B544", "Revisions", str(state.revision_count), f"of {config.MAX_REVISIONS} allowed"),
        ("⏱", "#F27BA8", "Run time", c.fmt_seconds(elapsed), "7 agents"),
    ]), unsafe_allow_html=True)


def show_summary(state: ResearchState):
    counts = report.verification_counts(state)
    total = sum(counts.values())
    words = len(state.final_summary.split())
    chips = [f'<span class="rm-badge green">✓ {counts["supported"]} of {total} claims supported</span>' if total else "",
             f'<span class="rm-badge gray">{words} words</span>',
             f'<span class="rm-badge gray">{len(state.papers)} papers</span>']
    st.markdown(" ".join(chips), unsafe_allow_html=True)
    st.markdown(report.numbered_citations(state.final_summary, state.papers))
    if counts["partial"]:
        st.caption(f"⚠️ {counts['partial']} claims are only partially supported; see the Verification tab.")
    with st.expander("Copy as plain text"):
        st.code(report.numbered_citations(state.final_summary, state.papers, links=False), language=None,
                wrap_lines=True)


def show_papers(state: ResearchState):
    query = st.text_input("Search the selected papers", placeholder="Filter by title, author or year",
                          label_visibility="collapsed")
    q = query.lower().strip()
    for n, p in enumerate(state.papers, 1):
        if q and q not in f"{p.title} {' '.join(p.authors)} {p.year}".lower():
            continue
        url = report.paper_url(p.paper_id)
        color, rel = c.relevance_label(p, state.papers)
        authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
        meta = " · ".join(x for x in (escape(authors), str(p.year or "n.d."),
                                       f"{p.citation_count} citations" if p.citation_count is not None else "") if x)
        links = (f'<a href="{escape(url)}" target="_blank">↗ Paper</a>' if url else "") + \
                (f'<a href="{escape(p.pdf_url)}" target="_blank">PDF</a>' if p.pdf_url else "")
        title = f'<a href="{escape(url)}" target="_blank">{escape(p.title)}</a>' if url else escape(p.title)
        with st.container(border=True):
            st.markdown(
                f'<div class="rm-row"><div class="rm-paper-num">{n}</div><div>'
                f'<div class="rm-paper-title">{title}</div>'
                f'<div class="rm-meta"><span class="rm-badge {color}">{rel}</span> &nbsp;{meta}</div>'
                f'<div class="rm-meta"><span class="rm-badge gray">{escape(p.source)}</span> &nbsp;{links}</div>'
                f'</div></div>', unsafe_allow_html=True)
            with st.expander("Abstract"):
                st.write(p.abstract or "No abstract.")


def show_comparison(state: ResearchState):
    if not state.comparison_table:
        st.info("No comparison table could be produced.")
        return
    st.markdown("#### Cross-paper comparison")
    st.caption("Methods, datasets and headline results extracted by the Reader from each paper.")
    st.markdown(report.numbered_citations(state.comparison_table, state.papers))


def show_verification(state: ResearchState):
    if not state.verdicts:
        st.info("No verification was run.")
        return
    counts = report.verification_counts(state)
    texts = {ch.chunk_id: ch for ch in all_chunks(state)}
    nums = report.numbering(state.papers)
    head, badges = st.columns([3, 2])
    head.markdown("#### Claim verification")
    head.caption("Every claim was checked only against the source passages it cites.")
    badges.markdown(
        f'<div style="text-align:right;margin-top:.6rem">'
        f'<span class="rm-badge green">✓ {counts["supported"]} supported</span> '
        f'<span class="rm-badge amber">! {counts["partial"]} partial</span> '
        f'<span class="rm-badge red">✕ {counts["unsupported"]} unsupported</span></div>', unsafe_allow_html=True)
    with_evidence = sum(any(cid in texts for cid in cl.chunk_ids) for cl in state.claims)
    st.markdown(f'<div class="rm-coverage">{with_evidence} of {len(state.claims)} claims cite source passages '
                f'· {len(state.claims)} claims reviewed against the evidence</div>', unsafe_allow_html=True)

    verdicts = {v.claim_id: v for v in state.verdicts}
    section = None
    for claim in state.claims:
        v = verdicts.get(claim.claim_id)
        if v is None:
            continue
        if claim.section and claim.section != section:
            section = claim.section
            st.markdown(f'<div class="rm-section-label">{escape(section)}</div>', unsafe_allow_html=True)
        sources = sorted({nums[paper_of(cid)] for cid in claim.chunk_ids if paper_of(cid) in nums})
        src = f"Sources [{', '.join(map(str, sources))}]" if sources else "No supporting source"
        reason = f'<div class="rm-reason">Reason: {escape(v.reason)}</div>' if v.label != "supported" and v.reason else ""
        with st.container(border=True):
            st.markdown(
                f'<div class="rm-row"><div class="rm-claim-num">C{claim.claim_id}</div><div>'
                f'<div>{escape(claim.text)}</div><div class="rm-meta">{c.badge(v.label)} &nbsp;{src}</div>'
                f'{reason}</div></div>', unsafe_allow_html=True)
            with st.expander(f"Source passages ({len(claim.chunk_ids)})"):
                for cid in claim.chunk_ids:
                    ch = texts.get(cid)
                    st.markdown(f"`{cid}`" + (f" · {ch.section}" if ch else ""))
                    st.write(ch.text if ch else "Passage not found.")


def show_infos(state: ResearchState):
    titles = {p.paper_id: p.title for p in state.papers}
    for info in state.infos:
        with st.expander(titles.get(info.paper_id, info.paper_id)):
            for field, label in (("problem", "Problem"), ("method", "Method"), ("dataset", "Dataset"),
                                 ("metrics", "Metrics"), ("key_findings", "Findings")):
                st.markdown(f"**{label}:** {getattr(info, field)}")
            st.caption("Evidence: " + (", ".join(info.evidence_chunk_ids) or "-"))


def show_result(run: dict):
    state: ResearchState = run["state"]
    agents = run.get("agents") or c.agents_from_log(state.log)
    st.markdown(c.pipeline_html(agents, run["elapsed"], True), unsafe_allow_html=True)
    st.markdown('<div class="rm-eyebrow" style="margin-top:1rem">Research report</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="rm-title" style="font-size:1.6rem">{escape(state.question)}</div>', unsafe_allow_html=True)

    b1, b2, b3 = st.columns(3)
    b1.download_button("Markdown", report.to_markdown(state), file_name="researchmind_report.md",
                       mime="text/markdown", use_container_width=True)
    try:
        b2.download_button("PDF", report.to_pdf(state), file_name="researchmind_report.pdf",
                           mime="application/pdf", type="primary", use_container_width=True)
    except Exception as e:  # missing fpdf2, unusual characters etc.: the other formats still work
        b2.caption(f"PDF export failed: {type(e).__name__}")
    b3.download_button("BibTeX", report.to_bibtex(state.papers), file_name="researchmind_references.bib",
                       mime="application/x-bibtex", use_container_width=True)

    show_metrics(state, run["elapsed"])
    tabs = st.tabs(["Summary", f"Papers ({len(state.papers)})", "Comparison",
                    f"Verification ({len(state.verdicts)})", "Paper details", "Log"])
    with tabs[0]:
        show_summary(state)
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


# ---------------------------------------------------------------- page

def _sidebar():
    with st.sidebar:
        st.markdown('<div class="rm-eyebrow">Recent research</div>', unsafe_allow_html=True)
        runs = history.list_runs()
        if not runs:
            st.caption("Finished runs appear here and reopen instantly, without new LLM calls.")
        for r in runs:
            when = datetime.fromisoformat(r["created"]).strftime("%d %b, %H:%M")
            label = r["question"] if len(r["question"]) <= 70 else r["question"][:68] + "…"
            if st.button(f"{label}\n\n{when} · {r['papers']} papers", key=f"run-{r['id']}", use_container_width=True):
                st.session_state["run_id"] = r["id"]
        st.divider()
        st.caption(f"LLM: {config.LLM_PROVIDER} ({config.GEMINI_MODEL if config.LLM_PROVIDER == 'gemini' else config.GROQ_MODEL})")


def _settings():
    with st.popover("⚙ Settings", use_container_width=True):
        config.SUMMARY_LENGTH = st.segmented_control(
            "Summary length (words)", list(LENGTHS), format_func=LENGTHS.get, key="length",
            default=config.SUMMARY_LENGTH if config.SUMMARY_LENGTH in LENGTHS else "medium") or "medium"
        config.MAX_PAPERS = st.slider("Number of papers", 3, 12, config.MAX_PAPERS, key="papers")
        config.MAX_REVISIONS = st.slider("Maximum revisions", 0, 3, config.MAX_REVISIONS, key="revisions")
        st.caption("Results are cached on disk; the same question runs much faster the second time.")


def page():
    _sidebar()
    st.markdown('<div class="rm-brand"><div class="rm-logo">✦</div>ResearchMind <span class="rm-beta">BETA</span></div>'
                '<div class="rm-eyebrow">Multi-agent research assistant</div>'
                '<div class="rm-title">What would you like to explore?</div>'
                '<div class="rm-subtitle">Ask a research question. Our agents will find, read, compare and verify '
                'the scientific literature.</div>', unsafe_allow_html=True)

    if not (config.GEMINI_API_KEY or config.GROQ_API_KEY):
        st.error("No LLM key found. Add `GEMINI_API_KEY` to the `.env` file and restart the app.")
        st.stop()

    def use_example():
        if st.session_state.get("example"):
            st.session_state["question"] = st.session_state["example"]

    st.pills("Examples", EXAMPLES, key="example", on_change=use_example, label_visibility="collapsed")
    with st.container(border=True):
        question = st.text_area("Research question", key="question", height=80, label_visibility="collapsed",
                                placeholder="e.g. How is contrastive learning used for medical image segmentation?")
        left, right = st.columns(2)
        with left:
            _settings()
        start = right.button("Start research  →", type="primary", use_container_width=True)

    box = st.empty()
    if start:
        if not question.strip():
            st.warning("Please enter a research question.")
        else:
            try:
                state, elapsed, agents = run_pipeline(question.strip(), box)
                st.session_state["run_id"] = history.save(state, elapsed, agents)
                st.rerun()  # redraw with the new run listed in the sidebar
            except Exception as e:  # LLM quota, network error etc.
                st.error(f"Run failed: {type(e).__name__}: {e}")
                return

    run = history.load(st.session_state["run_id"]) if st.session_state.get("run_id") else None
    if run:
        show_result(run)
