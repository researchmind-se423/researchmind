"""Writer agent: writes a structured literature summary, claim by claim, from source passages (chunks).

The output is not free text but a list of `Claim`s: each claim is one sentence plus the chunk
ids it rests on, and belongs to a section of the summary. This lets the Critic verify every
claim against its own passages. The readable summary is rendered from these claims; citations
are converted from chunk ids to paper ids.

If the Critic finds unsupported claims, the Writer is called again with that feedback (revision).
"""
import re

import config
import llm
import rag
from state import Chunk, Claim, ResearchState
from tools.pdf_parser import abstract_chunk

_BRACKET_ID = re.compile(r"\s*\[(?:arxiv|oa|s2|user):[^\]]*\]")

# Extra retrieval queries so the later sections of the summary have passages to stand on.
SECTION_QUERIES = (
    "datasets, benchmarks, evaluation metrics and reported results",
    "limitations, open challenges and future work",
)

SYSTEM = (
    "You are an academic writing assistant writing a literature review. Use ONLY the given "
    "passages; no outside knowledge. Write the review as a list of claims. Each claim is one "
    "factual sentence that is fully supported by the 1-3 passages it cites; it may start with a "
    "connective (e.g. 'In contrast', 'Similarly') so the text reads as connected prose. Do not put "
    "IDs or brackets inside the claim text. Never cite a passage that does not state the claim."
)


def length_preset(name: str | None = None) -> dict:
    """Settings for the chosen summary length (falls back to the default)."""
    name = name or config.SUMMARY_LENGTH
    return config.SUMMARY_LENGTHS.get(name, config.SUMMARY_LENGTHS["medium"])


def paper_of(chunk_id: str) -> str:
    """'arxiv:2301.00001#method-3' -> 'arxiv:2301.00001'"""
    return chunk_id.split("#", 1)[0]


def all_chunks(state: ResearchState) -> list[Chunk]:
    """If ingest did not run (no chunks), the paper abstracts are used as chunks."""
    return state.chunks or [c for p in state.papers for c in abstract_chunk(p)]


def gather_passages(state: ResearchState, budget: int = 0, per_paper: int = 0) -> list[Chunk]:
    """Passages for the Writer, up to `budget`:
    1. the Reader's evidence chunks (`per_paper` per paper),
    2. at least the abstract of every paper that has nothing yet,
    3. then, taking turns, the chunks closest to the question, to datasets/results and to
       limitations, so every section of the summary has material.
    """
    preset = length_preset()
    budget = budget or preset["passages"]
    per_paper = per_paper or preset["evidence_per_paper"]
    chunks = all_chunks(state)
    by_id = {c.chunk_id: c for c in chunks}
    picked: dict[str, Chunk] = {}
    for info in state.infos:
        for cid in info.evidence_chunk_ids[:per_paper]:
            if cid in by_id:
                picked.setdefault(cid, by_id[cid])
    for p in state.papers:  # no paper is left without a passage
        if not any(paper_of(cid) == p.paper_id for cid in picked):
            for c in abstract_chunk(p):
                picked.setdefault(c.chunk_id, c)

    store = rag.VectorStore(chunks)
    queries = [state.question] + [f"{state.question} {q}" for q in SECTION_QUERIES]
    ranked = [[c for c, _ in store.search(q, k=budget)] for q in queries]
    for i in range(budget):
        for lst in ranked:
            if len(picked) >= budget:
                return list(picked.values())
            if i < len(lst):
                picked.setdefault(lst[i].chunk_id, lst[i])
    return list(picked.values())


def render(claims: list[Claim], exclude: set[int] = frozenset()) -> str:
    """Turns claims into text, section by section and paragraph by paragraph; paper ids are
    appended as citations. Sections keep the order in which they first appear."""
    sections: dict[str, dict[int, list[str]]] = {}
    for c in claims:
        if c.claim_id in exclude:
            continue
        papers = list(dict.fromkeys(paper_of(cid) for cid in c.chunk_ids))
        cite = " " + " ".join(f"[{p}]" for p in papers) if papers else ""
        text = c.text.rstrip()
        end = text[-1] if text and text[-1] in ".!?" else "."
        paras = sections.setdefault(c.section.strip(), {})
        paras.setdefault(c.paragraph, []).append(f"{text.rstrip('.!?')}{cite}{end}")
    blocks = []
    for title, paras in sections.items():
        body = "\n\n".join(" ".join(paras[k]) for k in sorted(paras))
        blocks.append(f"### {title}\n\n{body}" if title else body)
    return "\n\n".join(blocks)


def _feedback(state: ResearchState) -> str:
    """The Critic's results on the previous draft: what must be fixed and why."""
    labels = {v.claim_id: v for v in state.verdicts}
    lines = []
    for c in state.claims:
        v = labels.get(c.claim_id)
        if v is None:
            continue
        mark = v.label.upper()
        reason = f" Reason: {v.reason}" if v.label != "supported" and v.reason else ""
        where = f" section={c.section!r}" if c.section else ""
        lines.append(f"- ({mark}) {c.text} cited={c.chunk_ids}{where}{reason}")
    return (
        "\n\nYour previous draft was checked against the passages:\n" + "\n".join(lines) + "\n"
        "Rewrite the full claim list with the same sections. Keep SUPPORTED claims. Fix UNSUPPORTED "
        "and PARTIAL claims by narrowing them to what the passages actually say or citing the right "
        "passage; drop them if no passage supports them."
    )


def _structure(preset: dict) -> str:
    """Section instructions for the prompt."""
    if preset["themes"] == 0:
        middle = '2. "Approaches": the main methods, compared with each other.\n'
    else:
        middle = (f"2. 1 to {preset['themes']} thematic sections, each titled after a family of approaches "
                  "you see in the passages (e.g. \"Prototype-based methods\"). Group papers that share an "
                  "idea and compare them within the section.\n")
    return (
        "Organise the review into sections, in this order:\n"
        '1. "Overview": the problem and why it matters, and the main lines of work.\n'
        + middle +
        '3. "Datasets and evaluation": datasets, metrics and reported results, with numbers when '
        "the passages give them.\n"
        '4. "Limitations and open problems": only limitations, gaps or future work that the passages '
        "state; leave this section out if they state none.\n"
        "Every claim names its section title and its paragraph number within that section."
    )


def parse_claims(data, valid_ids: set[str]) -> list[Claim]:
    items = data.get("claims") if isinstance(data, dict) else data
    claims = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        text = _BRACKET_ID.sub("", item["text"]).strip()
        if not text:
            continue
        ids = [cid for cid in item.get("chunk_ids") or [] if cid in valid_ids]  # drop invented ids
        para = item.get("paragraph")
        section = item.get("section")
        claims.append(Claim(claim_id=len(claims) + 1, text=text, chunk_ids=list(dict.fromkeys(ids)),
                            paragraph=para if isinstance(para, int) and para > 0 else 1,
                            section=section.strip() if isinstance(section, str) else ""))
    return claims


def writer_node(state: ResearchState) -> dict:
    if not state.papers:
        return {"final_summary": "No suitable papers were found.", "log": state.log + ["Writer: no papers"]}
    preset = length_preset()
    passages = gather_passages(state)
    titles = {p.paper_id: f"{p.title} ({p.year or 'n.d.'})" for p in state.papers}
    context = "\n\n".join(
        f"[{c.chunk_id}] {titles.get(paper_of(c.chunk_id), '')} / {c.section}\n{c.text}" for c in passages
    )
    table = f"\n\nComparison table (for structure only, do not cite it):\n{state.comparison_table}" \
        if state.comparison_table else ""
    revising = bool(state.verdicts)
    prompt = (
        f"Research question: {state.question}{table}\n\nPassages:\n{context}"
        + (_feedback(state) if revising else "")
        + f"\n\nWrite a literature review of about {preset['words']} words that answers the question, "
        "covers every paper that is relevant to it and compares the approaches.\n"
        + _structure(preset)
        + "\nReturn JSON: "
        '{"claims": [{"section": "Overview", "paragraph": 1, "text": "one sentence", '
        '"chunk_ids": ["passage id", ...]}]}'
    )
    claims, err = [], ""
    try:
        claims = parse_claims(llm.generate_json(prompt, SYSTEM), {c.chunk_id for c in passages})
    except (ValueError, RuntimeError) as e:
        err = f" ({type(e).__name__})"
    if not claims:
        return {"final_summary": "The summary could not be generated (the LLM returned no valid claims).",
                "claims": [], "log": state.log + [f"Writer: no claims generated{err}"]}
    stage = f"revision {state.revision_count}" if revising else "first draft"
    return {
        "claims": claims,
        "draft": render(claims),
        "verdicts": [],
        "log": state.log + [f"Writer ({stage}): {len(claims)} claims from {len(passages)} passages"],
    }
