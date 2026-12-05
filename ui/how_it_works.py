"""How it works: the agent architecture, how verification works and the tech stack."""
import streamlit as st

import config

DIAGRAM = """
digraph G {
  bgcolor="transparent"; rankdir=TB; nodesep=0.5; ranksep=0.3;
  node [shape=box, style="rounded,filled", fillcolor="#1C2131", color="#3A4258", fontcolor="#E6E8F0",
        fontname="Helvetica", fontsize=11, margin="0.18,0.1"];
  edge [color="#7C6CF2", arrowsize=0.7, fontname="Helvetica", fontsize=9, fontcolor="#8A91A6"];
  q [label="Research\\nquestion", shape=oval, fillcolor="#2A2350", color="#7C6CF2"];
  apis [label="OpenAlex\\nSemantic Scholar\\narXiv", shape=cylinder, fillcolor="#161A26"];
  store [label="Vector store\\n(BGE embeddings)", shape=cylinder, fillcolor="#161A26"];
  out [label="Verified report\\nMD · PDF · BibTeX", shape=oval, fillcolor="#173A2C", color="#3DD68C"];
  q -> Planner -> Search -> Ingest -> Reader -> Comparison -> Writer -> Critic;
  Critic -> Writer [label=" revise", style=dashed, constraint=false];
  {rank=same; Search; apis}
  {rank=same; Ingest; store}
  Critic -> out [label="done"];
  Search -> apis [dir=both, style=dotted, color="#3A4258"];
  Ingest -> store [style=dotted, color="#3A4258"];
  store -> Reader [style=dotted, color="#3A4258"];
  store -> Writer [style=dotted, color="#3A4258"];
}
"""

STEPS = (
    ("1 · Planner", "Turns the research question into 3-4 short search queries and a set of keywords."),
    ("2 · Search", "Queries OpenAlex, Semantic Scholar and arXiv, merges duplicate copies of the same paper "
                   "and ranks candidates by semantic similarity to the question, keyword overlap, recency "
                   "and citations. The top papers are kept."),
    ("3 · Ingest", "Downloads each open-access PDF, splits it into sections (Introduction, Method, Results…) "
                   "and into overlapping passages. Without a PDF, the abstract is used."),
    ("4 · Reader", "For every paper, retrieves the most relevant passages with RAG and extracts the problem, "
                   "method, datasets, metrics and findings, keeping the passages each field comes from."),
    ("5 · Comparison", "Builds a side-by-side table of the papers from the Reader's fields, plus a few "
                       "observations across papers, each tied to its sources."),
    ("6 · Writer", "Writes the literature summary as a list of one-sentence claims in sections. Every claim "
                   "must cite the passages that support it."),
    ("7 · Critic", "Checks each claim against only the passages it cites: supported, partially supported or "
                   "unsupported. Failing claims go back to the Writer; after the last revision, unsupported "
                   "claims are removed."),
)


def page():
    st.markdown('<div class="rm-eyebrow">How it works</div>'
                '<div class="rm-title">Seven agents, one verified review</div>'
                '<div class="rm-subtitle">ResearchMind is a LangGraph workflow. Each agent does one job and '
                'passes a shared state to the next; the Writer and the Critic loop until every claim is backed '
                'by its sources.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.graphviz_chart(DIAGRAM, use_container_width=True)

    st.markdown('<div class="rm-section-label">The agents</div>', unsafe_allow_html=True)
    st.markdown('<div class="rm-steps">' + "".join(
        f'<div class="rm-step"><b>{name}</b><span>{text}</span></div>' for name, text in STEPS) + "</div>",
        unsafe_allow_html=True)

    st.markdown('<div class="rm-section-label">Why the claims can be trusted</div>', unsafe_allow_html=True)
    st.markdown(
        "- **Real papers only.** Every paper comes from a search API, so no reference can be invented.\n"
        "- **Claim-level citations.** The summary is not free text: each sentence is a claim linked to the "
        "exact passages it rests on, and invented passage ids are dropped.\n"
        "- **Independent check.** The Critic sees one claim and its passages at a time and judges it without "
        "outside knowledge. Unsupported claims are revised or removed, and the Verification tab shows every "
        "verdict with its evidence.")

    st.markdown('<div class="rm-section-label">Tech stack</div>', unsafe_allow_html=True)
    st.markdown(
        f"- **Orchestration:** LangGraph state graph with a conditional Critic → Writer loop "
        f"(at most {config.MAX_REVISIONS} revisions by default)\n"
        f"- **LLM:** Google Gemini (`{config.GEMINI_MODEL}`, fallback `{config.GEMINI_FALLBACK_MODEL}`), "
        "with a disk cache and automatic fallback\n"
        f"- **RAG:** `{config.EMBEDDING_MODEL}` embeddings via `transformers`, cosine search with NumPy\n"
        "- **Sources:** OpenAlex, Semantic Scholar, arXiv; PDFs parsed with PyMuPDF\n"
        "- **Interface:** Streamlit; reports exported as Markdown, PDF (fpdf2) and BibTeX")
