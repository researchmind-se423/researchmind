"""The Research page: the new-research screen with the composer, the live pipeline while the agents
work, and the report screen with the follow-up chat."""
import time
from html import escape

import streamlit as st

import config
import graph
import history
import llm
import report
from agents import followup
from agents.writer import all_chunks, paper_of
from state import Paper, ResearchState
from tools import user_sources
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


def compiled_graph(start: str = "planner"):
    """The graph is rebuilt on every run (cheap). If it were cached, Streamlit would keep the old
    classes after reloading modules on a code change, and state validation would break.
    The expensive embedding model is loaded once and handed to the fresh rag module."""
    import rag
    rag._EMBEDDER = cached_embedder()
    return graph.build_graph(start)


# ---------------------------------------------------------------- running

def run_pipeline(state: ResearchState, box, start: str = "planner") -> tuple[ResearchState, float, dict]:
    """Runs the graph and redraws the pipeline card after every agent."""
    agents = c.new_agents()
    for node in ORDER[:ORDER.index(start)]:  # steps not needed (the user's own sources only)
        agents[node].update(status="done", lines=[f"{node.title()}: skipped, your sources only"])
    agents[start]["status"] = "running"
    begin = last = time.time()
    box.markdown(c.pipeline_html(agents, 0, False), unsafe_allow_html=True)
    values, seen = None, len(state.log)
    for mode, chunk in compiled_graph(start).stream(state, stream_mode=["updates", "values"]):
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
        box.markdown(c.pipeline_html(agents, now - begin, False), unsafe_allow_html=True)
    elapsed = time.time() - begin
    box.markdown(c.pipeline_html(agents, elapsed, True), unsafe_allow_html=True)
    return ResearchState(**values), elapsed, agents


def _sources() -> dict:
    return st.session_state.setdefault("sources", {})


def add_uploads(files) -> list[Paper]:
    """Uploaded PDFs -> papers (each file once). Errors are shown, not raised."""
    seen = st.session_state.setdefault("seen_files", set())
    papers = []
    for f in files or []:
        fid = getattr(f, "file_id", f.name)
        if fid in seen:
            continue
        seen.add(fid)
        try:
            papers.append(user_sources.from_upload(f.name, f.getvalue()))
        except ValueError as e:
            st.toast(f"{f.name}: {e}", icon="⚠️")
    return papers


def add_link(link: str) -> Paper | None:
    try:
        with st.spinner("Downloading the PDF…"):
            return user_sources.from_link(link)
    except ValueError as e:
        st.toast(str(e), icon="⚠️")
        return None


# ---------------------------------------------------------------- composer pieces

def model_menu(key: str):
    """The model picker: estimated requests left today; the others stay as automatic fallbacks."""
    current = st.session_state.setdefault("model", llm.current_model())
    m = config.MODELS[current]
    with st.popover(f"● {m['short']}", key=f"model_{key}"):
        st.markdown('<div class="rm-menu-head"><b>Choose a model</b><span>Automatic fallback is on</span></div>',
                    unsafe_allow_html=True)
        ids = list(config.MODELS)

        def caption(mid: str) -> str:
            if not llm.has_key(mid):
                return f"{config.MODELS[mid]['about']} · no API key in .env"
            return f"{config.MODELS[mid]['about']} · {llm.remaining(mid)} / {config.MODELS[mid]['limit']} left today"

        choice = st.radio("Model", ids, index=ids.index(current), key=f"model_radio_{key}",
                          format_func=lambda mid: config.MODELS[mid]["name"] + ("  ·  default" if mid == "gemini-flash" else ""),
                          captions=[caption(mid) for mid in ids], label_visibility="collapsed")
        if choice != current:
            if not llm.has_key(choice):
                st.warning("Add the model's API key to .env first.")
            else:
                st.session_state["model"] = choice
                llm.set_model(choice)
                st.rerun()
        st.caption("Request counts are estimates kept by the app; cached answers are free.")


def source_menu(key: str, only_mine: bool = False) -> list[Paper]:
    """'+ Add source': upload PDFs or add a link. Returns the papers added in this run."""
    added = []
    with st.popover("＋ Add source", key=f"sources_{key}"):
        files = st.file_uploader("Upload PDF", type=["pdf"], accept_multiple_files=True, key=f"upload_{key}",
                                 help="Add one or more papers", max_upload_size=30)
        added += add_uploads(files)
        link = st.text_input("Add link", key=f"link_{key}", placeholder="arXiv, DOI or PDF URL")
        if st.button("Add link", key=f"addlink_{key}", disabled=not link.strip()):
            paper = add_link(link)
            if paper:
                added.append(paper)
        if only_mine:
            st.toggle("Use only my sources", key="only_mine",
                      help="Skip the search and review only the papers you added.")
    return added


def settings_menu():
    with st.popover("⚙ Settings", key="settings"):
        config.SUMMARY_LENGTH = st.segmented_control(
            "Summary length (words)", list(LENGTHS), format_func=LENGTHS.get, key="length",
            default=config.SUMMARY_LENGTH if config.SUMMARY_LENGTH in LENGTHS else "medium") or "medium"
        config.MAX_PAPERS = st.slider("Number of papers", 3, 12, config.MAX_PAPERS, key="papers")
        config.MAX_REVISIONS = st.slider("Maximum revisions", 0, 3, config.MAX_REVISIONS, key="revisions")
        st.caption("Results are cached on disk; the same question runs much faster the second time.")


def source_chips(papers: dict, prefix: str):
    """The added sources as chips; clicking one removes it."""
    if not papers:
        return
    with st.container(horizontal=True, key=f"chips_{prefix}", gap="small"):
        for pid, p in list(papers.items()):
            icon = ":material/link:" if p.get("pdf_url") else ":material/description:"
            title = p["title"] if len(p["title"]) <= 38 else p["title"][:36] + "…"
            if st.button(f"{title}  ✕", key=f"chip_{prefix}_{pid}", icon=icon, help="Remove this source",
                         type="tertiary"):
                papers.pop(pid, None)
                st.rerun()


# ---------------------------------------------------------------- new research screen

def new_research_screen():
    st.markdown('<div class="rm-intro"><div class="rm-intro-mark">✦</div>'
                '<div class="rm-eyebrow">Multi-agent research assistant</div>'
                '<h1>What would you like to explore?</h1>'
                '<p>Ask a research question. Seven agents will find, read, compare and verify the scientific '
                'literature.</p></div>', unsafe_allow_html=True)
    if not (config.GEMINI_API_KEY or config.GROQ_API_KEY):
        st.error("No LLM key found. Add `GEMINI_API_KEY` to the `.env` file and restart the app.")
        return

    with st.container(key="new_screen"):
        sources = _sources()
        with st.container(key="composer"):
            source_chips(sources, "new")
            question = st.text_area("Research question", key="question", height=90, label_visibility="collapsed",
                                    placeholder="Ask a scientific research question…")
            with st.container(horizontal=True, key="actions_new", vertical_alignment="center", gap="small"):
                added = source_menu("new", only_mine=True)
                for p in added:
                    sources[p.paper_id] = p.model_dump()
                settings_menu()
                st.space("stretch")
                model_menu("new")
                send = st.button("", key="send_new", icon=":material/arrow_forward:", help="Start research",
                                 disabled=not question.strip())
        if added:
            st.rerun()  # show the new chips
        if st.session_state.get("only_mine") and sources:
            st.caption(f"Only your {len(sources)} source(s) will be reviewed; the search is skipped.")
        elif st.session_state.get("only_mine"):
            st.caption("Add at least one source to review only your sources.")
        if send:
            only = bool(st.session_state.get("only_mine")) and bool(sources)
            st.session_state["pending_run"] = {"question": question.strip(), "only_mine": only,
                                               "sources": list(sources.values())}
            st.rerun()

        st.markdown('<div class="rm-examples-title">Or try an example</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (col, ex) in enumerate(zip(cols, EXAMPLES)):
            if col.button(f"0{i + 1}  ·  {ex}", key=f"example_{i}", width="stretch"):
                st.session_state["question"] = ex
                st.rerun()


# ---------------------------------------------------------------- report screen

def report_header(state: ResearchState, model: str, note: str = "", run: dict | None = None):
    left, right = st.columns([3, 1.3], vertical_alignment="top")
    m = config.MODELS.get(model or "", {})
    extra = '<i></i><span>Updated with your sources</span>' if run and run.get("updated") else ""
    left.markdown(
        f'<div class="rm-report-head"><div class="rm-eyebrow">Research report</div><h1>{escape(state.question)}</h1>'
        f'<div class="rm-report-meta"><span>◷ Saved automatically</span>'
        + (f'<i></i><span class="rm-model"><span class="rm-dot"></span>{escape(m["name"])}</span>' if m else "")
        + extra + '</div></div>', unsafe_allow_html=True)
    if run:
        with right.container(horizontal=True, key="exports", gap="small"):
            st.download_button("Markdown", report.to_markdown(state), file_name="researchmind_report.md",
                               mime="text/markdown", icon=":material/download:")
            st.download_button("BibTeX", report.to_bibtex(state.papers), file_name="researchmind_references.bib",
                               mime="application/x-bibtex", icon=":material/menu_book:")
            try:
                st.download_button("PDF", report.to_pdf(state), file_name="researchmind_report.pdf",
                                   mime="application/pdf", type="primary", icon=":material/picture_as_pdf:")
            except Exception as e:  # missing fpdf2, unusual characters etc.: the other formats still work
                st.caption(f"PDF export failed: {type(e).__name__}")
    if note:
        st.markdown(f'<div class="rm-notice">✦ <span>{escape(note)}</span></div>', unsafe_allow_html=True)


def show_metrics(state: ResearchState, elapsed: float):
    counts = report.verification_counts(state)
    total = sum(counts.values())
    full_text = {ch.paper_id for ch in state.chunks if ch.section != "abstract"}
    found = next((l for l in state.log if l.startswith("Search:")), "")
    n_found = found.split(" results")[0].split()[-1] if " results" in found else str(len(state.papers))
    pct = f"{100 * counts['supported'] / total:.0f}% fully supported" if total else "not verified"
    st.markdown(c.metrics_html([
        ("⌕", "#8B82FF", "Papers found", n_found, f"{len(state.papers)} selected"),
        ("▤", "#4EA8F5", "Full text", f"{len(full_text)}/{len(state.papers)}", f"{len(state.chunks)} passages"),
        ("✓", "#5AC58F", "Supported claims", f"{counts['supported']}/{total}" if total else "-", pct),
        ("✦", "#E0A24B", "Revisions", str(state.revision_count), f"of {config.MAX_REVISIONS} allowed"),
        ("◷", "#E07BA8", "Run time", c.fmt_seconds(elapsed), "7 agents"),
    ]), unsafe_allow_html=True)


def show_summary(state: ResearchState):
    from markdown_it import MarkdownIt

    counts = report.verification_counts(state)
    total = sum(counts.values())
    mine = sum(user_sources.is_user(p.paper_id) for p in state.papers)
    chips = [f'<span class="rm-badge green">✓ {counts["supported"]} of {total} claims supported</span>' if total else "",
             f'<span>{len(state.final_summary.split())} words</span>', f'<span>{len(state.papers)} papers</span>',
             f'<span class="rm-badge violet">{mine} your source{"s" if mine != 1 else ""}</span>' if mine else ""]
    st.markdown(f'<div class="rm-summary-meta"><div>{"".join(chips)}</div></div>', unsafe_allow_html=True)
    html = MarkdownIt("commonmark").render(report.numbered_citations(state.final_summary, state.papers))
    html = html.replace("<a ", '<a target="_blank" ')
    st.markdown(f'<div class="rm-summary">{html}</div>', unsafe_allow_html=True)
    if counts["partial"]:
        st.caption(f"{counts['partial']} claims are only partially supported; see the Verification tab.")
    with st.expander("Copy as plain text"):
        st.code(report.numbered_citations(state.final_summary, state.papers, links=False), language=None,
                wrap_lines=True)


def show_papers(state: ResearchState):
    query = st.text_input("Search the selected papers", placeholder="Search by title, author or year",
                          label_visibility="collapsed", icon=":material/search:", key="paper_search")
    q = query.lower().strip()
    shown = 0
    for n, p in enumerate(state.papers, 1):
        if q and q not in f"{p.title} {' '.join(p.authors)} {p.year}".lower():
            continue
        shown += 1
        url = report.paper_url(p.paper_id) or p.pdf_url
        if user_sources.is_user(p.paper_id):
            color, rel = "violet", "Your source"
        else:
            color, rel = c.relevance_label(p, state.papers)
        authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
        meta = " · ".join(x for x in (escape(authors) or ("Added by you" if rel == "Your source" else ""),
                                       str(p.year or "n.d."),
                                       f"{p.citation_count} citations" if p.citation_count is not None else "") if x)
        links = (f'<a href="{escape(url)}" target="_blank">↗ Paper</a>' if url else "") + \
                (f'<a href="{escape(p.pdf_url)}" target="_blank">PDF</a>' if p.pdf_url and p.pdf_url != url else "")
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
    if not shown:
        st.caption("No matching papers. Try a different title, author or year.")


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
        f'<div style="text-align:right;margin-top:1rem">'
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
        reason = f'<div class="rm-reason">Critic: {escape(v.reason)}</div>' if v.label != "supported" and v.reason else ""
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
    st.markdown("#### Structured paper extractions")
    st.caption("Problem, method, data, metrics and findings extracted by the Reader agent.")
    titles = {p.paper_id: p.title for p in state.papers}
    for i, info in enumerate(state.infos):
        with st.expander(titles.get(info.paper_id, info.paper_id), expanded=i == 0):
            for field, label in (("problem", "Problem"), ("method", "Method"), ("dataset", "Dataset"),
                                 ("metrics", "Metrics"), ("key_findings", "Findings")):
                st.markdown(f"**{label}:** {getattr(info, field)}")
            st.caption("Evidence: " + (", ".join(info.evidence_chunk_ids) or "-"))


def followup_panel(run: dict):
    state: ResearchState = run["state"]
    messages = run.get("conversation") or []
    with st.container(key="followup"):
        st.markdown(f'<div class="rm-follow-head"><div><div class="rm-eyebrow">Follow-up</div>'
                    f'<h3>Ask the research</h3></div><span class="rm-badge gray">▤ {len(state.papers)} papers</span>'
                    f'</div>', unsafe_allow_html=True)
        with st.container(height=420, key="thread", autoscroll=True):
            empty = st.empty()
            if not messages:
                empty.markdown('<div class="rm-empty"><span>✦</span><b>Continue exploring</b>'
                            '<p>Ask a question grounded in the papers from this research.</p></div>',
                            unsafe_allow_html=True)
            for msg in messages:
                st.markdown(c.message_html(msg, state.papers), unsafe_allow_html=True)
            thinking = st.empty()
        with st.container(key="followup_input"):
            prompt = st.chat_input(f"Ask about these {len(state.papers)} papers…", key="ask",
                                   accept_file="multiple", file_type=["pdf"])
            with st.container(horizontal=True, key="actions_follow", vertical_alignment="center", gap="small"):
                new = source_menu("follow")
                st.space("stretch")
                model_menu("follow")
    if prompt:
        new += add_uploads(prompt.files)
        if prompt.text and prompt.text.strip():
            empty.empty()
            ask(run, prompt.text.strip(), thinking)
    if new:
        add_sources(run, new)


def ask(run: dict, text: str, box):
    state: ResearchState = run["state"]
    box.markdown(c.message_html({"role": "user", "text": text}, state.papers)
                 + '<div class="rm-msg assistant"><span class="rm-avatar">RM</span><div class="rm-msg-body">'
                   '<p>Checking the existing papers…</p></div></div>', unsafe_allow_html=True)
    llm.reset_served()
    try:
        answer = followup.answer(state, text, run.get("conversation") or [])
    except RuntimeError as e:
        st.session_state["notice"] = f"The follow-up could not be answered: {e}"
        st.rerun()
    history.add_messages(run["id"], {"role": "user", "text": text}, answer)
    note = llm.fallback_note()
    if note:
        st.session_state["notice"] = note
    st.rerun()


def add_sources(run: dict, papers: list[Paper]):
    """Reads the new sources and rewrites and re-verifies the summary with them."""
    with st.spinner(f"Reading {len(papers)} new source(s), then rewriting and re-verifying the summary…"):
        llm.reset_served()
        try:
            state = graph.add_sources(run["state"], papers)
            if state is run["state"]:
                st.toast("These sources are already in this research.")
                return
            state = ResearchState(**compiled_graph("comparison").invoke(state))
        except RuntimeError as e:
            st.session_state["notice"] = f"The summary could not be regenerated: {e}"
            st.rerun()
    history.update(run["id"], state=state, updated=True)
    titles = ", ".join(p.title for p in papers)
    st.session_state["notice"] = (f"Source ready: {titles}. The summary was regenerated with the new evidence "
                                  f"and verified again. " + llm.fallback_note()).strip()
    st.rerun()


def report_screen(run: dict):
    state: ResearchState = run["state"]
    report_header(state, run.get("model", ""), st.session_state.pop("notice", ""), run)
    side, main = st.columns([1, 2.6], gap="medium")
    with side.container(key="side"):
        agents = run.get("agents") or c.agents_from_log(state.log)
        with st.expander(c.pipeline_label(agents, run["elapsed"]), icon=":material/check_circle:"):
            st.markdown(c.pipeline_html(agents, run["elapsed"], True), unsafe_allow_html=True)
        followup_panel(run)
    with main:
        show_metrics(state, run["elapsed"])
        with st.container(key="report_card"):
            tabs = st.tabs(["Summary", f"Papers ({len(state.papers)})", "Comparison",
                            f"Verification ({len(state.verdicts)})", "Reader details", "Run log"])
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


def running_screen(job: dict):
    """Starts a run: the pipeline fills in live on the left, then the report opens."""
    state = ResearchState(question=job["question"], user_papers=[Paper(**p) for p in job["sources"]])
    start = "planner"
    if job["only_mine"]:
        state = state.model_copy(update={"papers": state.user_papers})
        start = "ingest"
    model = st.session_state.get("model", llm.current_model())
    report_header(state, model)
    side, main = st.columns([1, 2.6], gap="medium")
    box = side.empty()
    main.markdown('<div class="rm-waiting-card"><b>The agents are working on your question</b>'
                  'The report opens here once the Critic has verified every claim. This takes 1-3 minutes.</div>',
                  unsafe_allow_html=True)
    llm.reset_served()
    try:
        result, elapsed, agents = run_pipeline(state, box, start)
    except Exception as e:  # LLM quota, network error etc.
        st.error(f"Run failed: {type(e).__name__}: {e}")
        return
    note = llm.fallback_note()
    st.session_state["run_id"] = history.save(result, elapsed, agents, model=model, note=note)
    if note:
        st.session_state["notice"] = note
    st.session_state["sources"] = {}
    st.rerun()


def page():
    llm.set_model(st.session_state.setdefault("model", llm.current_model()))
    job = st.session_state.pop("pending_run", None)
    if job:
        running_screen(job)
        return
    run = history.load(st.session_state["run_id"]) if st.session_state.get("run_id") else None
    if run:
        report_screen(run)
    else:
        st.session_state.pop("run_id", None)
        new_research_screen()
