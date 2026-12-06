"""How it works: the agent flow, what each agent does, why the claims can be trusted, the tech stack."""
import streamlit as st

import config
from ui import sidebar

RESEARCH_PAGE = None  # set by app.py, for the "Start researching" button

FLOW = ("Research question", "Planner", "Search", "Ingest", "Reader", "Comparison", "Writer", "Critic",
        "Verified report")

AGENTS = (
    ("Planner", "✦", "Turns the research question into 3-4 focused search queries and a set of keywords."),
    ("Search", "⌕", "Queries OpenAlex, Semantic Scholar and arXiv, merges duplicates and ranks the candidates by "
                    "semantic similarity, keyword overlap, recency and citations. Your own sources are always kept."),
    ("Ingest", "▤", "Downloads each open-access PDF, splits it into sections and overlapping passages, and builds "
                    "the vector store. Without a PDF, the abstract is used."),
    ("Reader", "▤", "Retrieves the most relevant passages of every paper with RAG and extracts its problem, method, "
                    "datasets, metrics and findings, keeping the passages each field comes from."),
    ("Comparison", "✦", "Builds a side-by-side table of the papers from the Reader's fields, plus a few "
                        "observations across papers, each tied to its sources."),
    ("Writer", "✦", "Writes the literature summary as one-sentence claims in sections. Every claim must cite the "
                    "passages that support it."),
    ("Critic", "✓", "Checks each claim against only the passages it cites. Weak claims go back to the Writer; "
                    "after the last revision, unsupported claims are removed."),
    ("Follow-up", "?", "Answers your follow-up questions from the same passages, with the Critic checking every "
                       "claim, so the conversation stays grounded in the papers."),
)

TRUST = (
    ("⌕", "Only real papers", "Every source comes from a scholarly search API or from you, so no reference "
                              "can be invented."),
    ("▤", "Passage-level citations", "The summary is not free text: each sentence is a claim linked to the exact "
                                     "passages it rests on, and invented passage ids are dropped."),
    ("✓", "Independent criticism", "The Critic judges one claim and its passages at a time, without outside "
                                   "knowledge. The Verification tab shows every verdict with its evidence."),
)


def page():
    stack = (
        ("LangGraph", "Agent orchestration"),
        ("Google Gemini", f"{config.GEMINI_MODEL}, fallback {config.GEMINI_FALLBACK_MODEL}"),
        ("Groq", "Llama 3.3 70B, optional"),
        ("BGE embeddings", config.EMBEDDING_MODEL.split("/")[-1] + " · RAG"),
        ("OpenAlex", "Scholarly search"),
        ("Semantic Scholar", "Paper metadata"),
        ("PyMuPDF", "PDF extraction"),
        ("Streamlit", "Interface · fpdf2 for PDF reports"),
    )
    flow = '<span class="rm-flow-arrow">→</span>'.join(
        f'<div class="rm-flow-step{" end" if i in (0, len(FLOW) - 1) else ""}"><span>'
        f'{"?" if i == 0 else "✓" if i == len(FLOW) - 1 else i}</span>{name}</div>' for i, name in enumerate(FLOW))
    st.markdown(
        '<div class="rm-how"><section class="rm-how-hero"><div class="rm-eyebrow">From question to verified evidence'
        '</div><h1>Research you can trace,<br><span>not just trust.</span></h1>'
        '<p>ResearchMind coordinates seven specialised agents to search the scientific record, read primary sources '
        'and verify every claim before it reaches your report.</p></section></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([2, 1, 2])
    if mid.button("Start researching  →", type="primary", width="stretch", key="how_start"):
        sidebar.new_research()
        st.switch_page(RESEARCH_PAGE)

    st.markdown(
        '<div class="rm-how"><section class="rm-how-section"><div class="rm-eyebrow">The agent flow</div>'
        '<h2>One question, seven specialists</h2><p>Each stage produces structured evidence for the next. Nothing is '
        'written before the papers have been found, read and compared.</p>'
        f'<div class="rm-flow"><div class="rm-flow-row">{flow}</div>'
        f'<div class="rm-flow-loop">↺ The Critic returns weak claims to the Writer for revision '
        f'(at most {config.MAX_REVISIONS} times)</div>'
        '<div class="rm-flow-notes"><div><b>⌕ Search across trusted indexes</b>OpenAlex · Semantic Scholar · arXiv'
        '</div><div><b>▤ Evidence-aware retrieval</b>Ingest builds a vector store used by the Reader, the Writer '
        'and follow-up answers</div></div></div></section>'

        '<section class="rm-how-section"><div class="rm-eyebrow">Specialised by design</div>'
        '<h2>What each agent does</h2><div class="rm-agent-grid">'
        + "".join(f'<article><span>0{i}</span><div class="rm-ico">{icon}</div><h3>{name}</h3><p>{text}</p></article>'
                  for i, (name, icon, text) in enumerate(AGENTS, 1)) + '</div></section>'

        '<section class="rm-how-section rm-trust"><div><div class="rm-eyebrow">Built for verifiability</div>'
        '<h2>Why the claims can be trusted</h2><p style="color:var(--muted)">A polished answer is not enough. '
        'ResearchMind keeps the evidence chain from each sentence back to the literature.</p></div>'
        '<div class="rm-trust-list">'
        + "".join(f'<div><span class="rm-badge violet">{icon}</span><p><b>{title}</b>{text}</p></div>'
                  for icon, title, text in TRUST) + '</div></section>'

        '<section class="rm-how-section"><div class="rm-eyebrow">Under the hood</div><h2>Technology stack</h2>'
        '<p>A focused stack for agentic reasoning, retrieval and scientific document processing.</p>'
        '<div class="rm-stack">'
        + "".join(f'<div><span>{name[:2].upper()}</span><p style="margin:0"><b>{name}</b><small>{role}</small></p></div>'
                  for name, role in stack) + '</div></section></div>', unsafe_allow_html=True)
