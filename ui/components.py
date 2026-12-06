"""HTML pieces of the interface. Pure functions (no Streamlit calls) so they can be tested.
Every piece of dynamic text goes through html.escape."""
import re
from datetime import datetime
from html import escape

import report
from state import Paper

# (graph node, name shown, what it does)
AGENTS = (
    ("planner", "Planner", "Splits the question into search queries"),
    ("search", "Search", "Finds and ranks papers"),
    ("ingest", "Ingest", "Downloads and splits the PDFs"),
    ("reader", "Reader", "Extracts methods, data and results"),
    ("comparison", "Comparison", "Builds the comparison table"),
    ("writer", "Writer", "Writes the cited summary"),
    ("critic", "Critic", "Verifies every claim"),
)
LABELS = {
    "supported": ("green", "✓ Supported"),
    "partial": ("amber", "! Partially supported"),
    "unsupported": ("red", "✕ Unsupported · removed from summary"),
}
_PREFIX = re.compile(r"^[A-Za-z]+(?: \([^)]*\))?:\s*")


def agent_note(line: str) -> str:
    """'Search: 63 results -> 8 papers selected' -> '63 results → 8 papers selected'."""
    return _PREFIX.sub("", line).replace("->", "→")


def new_agents() -> dict:
    return {node: {"status": "waiting", "seconds": 0.0, "lines": []} for node, _, _ in AGENTS}


def agents_from_log(log: list[str]) -> dict:
    """Rebuilds the pipeline view from a run's log, for runs saved without per-agent timings."""
    agents = new_agents()
    node = "planner"
    for line in log:
        if line.startswith("Planner"):
            node = "planner"
        elif line.startswith("Search"):
            node = "search"
        elif line.startswith("Reader: full text") or line.startswith("Reader: no papers"):
            node = "ingest"
        elif line.startswith("Reader"):
            node = "reader"
        elif line.startswith("Comparison"):
            node = "comparison"
        elif line.startswith("Writer"):
            node = "writer"
        elif line.startswith("Critic"):
            node = "critic"
        elif line.startswith("Sources"):
            node = "ingest"
        agents[node]["lines"].append(line)  # warnings stay with the agent that logged before them
        agents[node]["status"] = "done"
    return agents


def fmt_seconds(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}" if s >= 60 else f"{s}s"


def pipeline_html(agents: dict, elapsed: float, finished: bool) -> str:
    done = sum(a["status"] == "done" for a in agents.values())
    total = len(AGENTS)
    rows = []
    for i, (node, name, purpose) in enumerate(AGENTS, 1):
        a = agents.get(node) or {"status": "waiting", "seconds": 0, "lines": []}
        status = a["status"]
        icon = {"done": "✓", "running": '<span class="rm-pulse"></span>'}.get(status, str(i))
        notes = [l for l in a["lines"] if not l.startswith("Warning")]
        warns = [l for l in a["lines"] if l.startswith("Warning")]
        note = escape(agent_note(notes[-1])) if notes else escape(purpose)
        warn = "".join(f'<div class="rm-agent-warn">! {escape(agent_note(w))}</div>' for w in warns[-1:])
        when = (fmt_seconds(a["seconds"]) if a["seconds"] else "") if status == "done" else \
            ("running…" if status == "running" else "")
        tag = {"done": "Done", "running": "Running"}.get(status, "Waiting")
        rows.append(
            f'<div class="rm-agent {status}"><div class="rm-agent-icon">{icon}</div>'
            f'<div class="rm-agent-body"><div class="rm-agent-name"><span>{name} '
            f'<em class="rm-agent-tag {status}">{tag}</em></span>'
            f'<span class="rm-agent-time">{when}</span></div>'
            f'<div class="rm-agent-note">{note}</div>{warn}</div></div>'
        )
    title = "Research complete" if finished else "Research in progress"
    badge = '<span class="rm-badge green">DONE</span>' if finished else '<span class="rm-badge violet rm-live">RUNNING</span>'
    pct = 100 if finished else round(100 * done / total)
    return (
        f'<div class="rm-pipe"><div class="rm-pipe-head"><div><div class="rm-eyebrow">Agent pipeline</div>'
        f'<div class="rm-pipe-title">{title}</div></div>{badge}</div>'
        f'<div class="rm-progress"><div style="width:{pct}%"></div></div>'
        f'<div class="rm-pipe-count">{done} of {total} agents complete</div>'
        f'<div class="rm-agents">{"".join(rows)}</div>'
        f'<div class="rm-pipe-foot"><span>◷ Total run time</span><b>{fmt_seconds(elapsed)}</b></div></div>'
    )


def pipeline_label(agents: dict, elapsed: float) -> str:
    """One-line label of a finished pipeline: 'Research complete · 7/7 agents · 1:17'."""
    done = sum(a.get("status") == "done" for a in agents.values()) if agents else len(AGENTS)
    return f"Research complete · {done}/{len(AGENTS)} agents · {fmt_seconds(elapsed)}"


def metrics_html(items: list[tuple[str, str, str, str, str]]) -> str:
    """items: (icon, tint colour, label, value, sub-text)."""
    cards = []
    for icon, tint, label, value, sub in items:
        cards.append(
            f'<div class="rm-metric"><div class="rm-metric-icon" style="background:{tint}26;color:{tint}">{icon}</div>'
            f'<div><div class="rm-metric-label">{escape(label)}</div><div class="rm-metric-value">{escape(value)}</div>'
            f'<div class="rm-metric-sub">{escape(sub)}</div></div></div>'
        )
    return f'<div class="rm-metrics">{"".join(cards)}</div>'


def badge(label: str) -> str:
    color, text = LABELS[label]
    return f'<span class="rm-badge {color}">{text}</span>'


def relevance_label(paper: Paper, papers: list[Paper]) -> tuple[str, str]:
    """Relative to the best selected paper, since the score is not a percentage."""
    best = max((p.relevance for p in papers), default=0) or 1
    ratio = paper.relevance / best
    if ratio >= 0.8:
        return "green", "High relevance"
    if ratio >= 0.6:
        return "violet", "Medium relevance"
    return "gray", "Related"


# ---------------------------------------------------------------- sidebar, chat, sources

GROUPS = ("Today", "Yesterday", "Previous 7 days", "Older")


def group_runs(runs: list[dict], query: str = "", now: datetime | None = None) -> dict[str, list[dict]]:
    """Runs matching the search text, by date group (groups without runs are left out)."""
    from history import group_of

    q = query.lower().strip()
    groups: dict[str, list[dict]] = {g: [] for g in GROUPS}
    for r in runs:
        if q and q not in r["question"].lower():
            continue
        groups[group_of(r["created"], now)].append(r)
    return {g: rs for g, rs in groups.items() if rs}


def run_time_label(created: str, group: str) -> str:
    try:
        t = datetime.fromisoformat(created)
    except ValueError:
        return ""
    if group in ("Today", "Yesterday"):
        return t.strftime("%H:%M")
    return t.strftime("%a") if group == "Previous 7 days" else t.strftime("%d %b")


_NUM = re.compile(r"\[(\d+)\]")


def cited_html(text: str, papers: list[Paper]) -> str:
    """Escaped text with [paper id] citations turned into numbered citation marks."""
    numbered = escape(report.numbered_citations(text, papers, links=False))
    return _NUM.sub(r'<span class="rm-cite">[\1]</span>', numbered)


def message_html(msg: dict, papers: list[Paper]) -> str:
    if msg.get("role") == "user":
        return (f'<div class="rm-msg user"><div class="rm-msg-body"><p>{escape(msg.get("text", ""))}</p></div>'
                f'<span class="rm-avatar">You</span></div>')
    if msg.get("insufficient"):
        pill = '<span class="rm-badge amber">! Insufficient evidence</span>'
    else:
        counts = msg.get("counts") or {}
        kept = counts.get("supported", 0) + counts.get("partial", 0)
        pill = f'<span class="rm-badge green">✓ Verified · {kept} claims</span>'
    return (f'<div class="rm-msg assistant"><span class="rm-avatar">RM</span><div class="rm-msg-body">'
            f'<div class="rm-msg-meta"><b>ResearchMind</b>{pill}</div>'
            f'<p>{cited_html(msg.get("text", ""), papers)}</p></div></div>')


def chips_html(papers: list[Paper]) -> str:
    chips = "".join(f'<span class="rm-chip">{"🔗" if p.pdf_url else "📄"} <b>{escape(p.title)}</b>'
                    f'<small>ready</small></span>' for p in papers)
    return f'<div class="rm-chips">{chips}</div>' if chips else ""
