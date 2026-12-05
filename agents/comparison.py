"""Comparison agent: builds a method comparison table from the Reader's PaperInfo records.

The table is built deterministically from the PaperInfo fields; the LLM only shortens the cells
and writes observations across papers. If the LLM fails, the raw fields are clipped instead, so
the table is always produced and never goes beyond the Reader's evidence-backed output.
"""
import re

import llm
from state import NOT_STATED, Paper, PaperInfo, ResearchState

COLUMNS = (  # (table header, PaperInfo field)
    ("Approach", "method"),
    ("Dataset", "dataset"),
    ("Metrics", "metrics"),
    ("Results", "key_findings"),
)
MAX_CELL = 160
MAX_TITLE = 60
_ID_RE = re.compile(r"\b(?:arxiv|oa|s2|user):[^\s,;\[\]]*[^\s,;\[\].]")  # paper ids inside text

SYSTEM = (
    "You compare scientific papers. Use ONLY the extracted fields you are given; never add "
    "facts. Shorten each field to a compact table cell (at most ~12 words, keep dataset names "
    "and numbers). If a field is \"not stated\", keep it as \"-\". Then write 2-4 short "
    "observations that compare the papers (shared datasets, differing approaches, best "
    "results), each listing the paper IDs it is based on."
)


def _clip(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def _cell(text: str) -> str:
    """Markdown table cell: pipes are escaped, empty / not stated becomes '-'."""
    if not text or text.strip() in (NOT_STATED, "-"):
        return "-"
    return _clip(text, MAX_CELL).replace("|", "\\|")


def _bracket_ids(text: str) -> str:
    """Puts every paper id in the text into its own brackets so it can be numbered later:
    'shared by [arxiv:1, oa:W2]' -> 'shared by [arxiv:1] [oa:W2]', 'arxiv:1 uses' -> '[arxiv:1] uses'."""
    def group(m: re.Match) -> str:
        ids = _ID_RE.findall(m.group(1))
        return " ".join(f"[{i}]" for i in ids) if ids else m.group(0)

    text = re.sub(r"\[([^\]]*)\]", group, text)
    return re.sub(r"(?<!\[)" + _ID_RE.pattern, lambda m: f"[{m.group(0)}]", text)


def build_table(papers: list[Paper], infos: list[PaperInfo], cells: dict[str, dict] | None = None) -> str:
    """One row per paper. `cells` are the LLM-shortened cells; without them the raw fields are clipped."""
    by_id = {i.paper_id: i for i in infos}
    cells = cells or {}
    header = "| Paper | Year | " + " | ".join(c for c, _ in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 2)
    rows = [header, sep]
    for p in papers:
        info = by_id.get(p.paper_id)
        if info is None:
            continue
        short = cells.get(p.paper_id, {})
        values = []
        for col, field in COLUMNS:
            raw = getattr(info, field)
            v = short.get(col.lower()) if raw != NOT_STATED else None  # the LLM cannot fill a 'not stated' field
            values.append(_cell(v if isinstance(v, str) and v.strip() else raw))
        title = _clip(p.title, MAX_TITLE).replace("|", "\\|")
        rows.append(f"| {title} [{p.paper_id}] | {p.year or '-'} | " + " | ".join(values) + " |")
    return "\n".join(rows) if len(rows) > 2 else ""


def _ask_llm(question: str, papers: list[Paper], infos: list[PaperInfo]) -> tuple[dict, list[str]]:
    """Asks the LLM for shortened cells and sourced observations. Returns empty values on error."""
    titles = {p.paper_id: p.title for p in papers}
    blocks = []
    for i in infos:
        fields = "\n".join(f"  {col.lower()}: {getattr(i, f)}" for col, f in COLUMNS)
        blocks.append(f"[{i.paper_id}] {titles.get(i.paper_id, '')}\n{fields}")
    prompt = (
        f"Research question: {question}\n\nPapers:\n" + "\n\n".join(blocks) + "\n\n"
        'Return JSON: {"rows": {"<paper id>": {"approach": "...", "dataset": "...", '
        '"metrics": "...", "results": "..."}}, '
        '"observations": [{"text": "...", "paper_ids": ["<paper id>", ...]}]}'
    )
    try:
        data = llm.generate_json(prompt, SYSTEM)
    except (ValueError, RuntimeError):
        return {}, []
    if not isinstance(data, dict):
        return {}, []

    valid = set(titles)
    rows = data.get("rows") if isinstance(data.get("rows"), dict) else {}
    cells = {pid: r for pid, r in rows.items() if pid in valid and isinstance(r, dict)}

    observations = []
    for o in data.get("observations") or []:
        if not isinstance(o, dict) or not isinstance(o.get("text"), str):
            continue
        text = o["text"].strip()
        inline = _ID_RE.findall(text)
        if any(pid not in valid for pid in inline):  # the text contains an invented id
            continue
        if inline:  # the model wrote the sources into the text: do not add them again
            observations.append(_bracket_ids(text))
            continue
        ids = [pid for pid in o.get("paper_ids") or [] if pid in valid]
        if ids:  # observations without a source are dropped
            observations.append(f"{text} " + " ".join(f"[{pid}]" for pid in ids))
    return cells, observations


def comparison_node(state: ResearchState) -> dict:
    infos = [i for i in state.infos if i.paper_id in {p.paper_id for p in state.papers}]
    if not infos:
        return {"comparison_table": "", "log": state.log + ["Comparison: nothing to compare"]}
    cells, observations = _ask_llm(state.question, state.papers, infos)
    table = build_table(state.papers, infos, cells)
    if observations:
        table += "\n\n**Observations**\n\n" + "\n".join(f"- {o}" for o in observations)
    mode = "shortened by the LLM" if cells else "raw fields (LLM unavailable)"
    log = f"Comparison: table of {len(infos)} papers, {len(observations)} observations ({mode})"
    return {"comparison_table": table, "log": state.log + [log]}
