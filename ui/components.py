"""HTML pieces of the interface. Pure functions (no Streamlit calls) so they can be tested.
Every piece of dynamic text goes through html.escape."""
import re
from html import escape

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
    for node, name, purpose in AGENTS:
        a = agents.get(node) or {"status": "waiting", "seconds": 0, "lines": []}
        status = a["status"]
        icon = {"done": "✓", "running": '<span class="rm-spin">◌</span>'}.get(status, "•")
        notes = [l for l in a["lines"] if not l.startswith("Warning")]
        warns = [l for l in a["lines"] if l.startswith("Warning")]
        note = escape(agent_note(notes[-1])) if notes else escape(purpose)
        warn = "".join(f'<div class="rm-agent-warn">⚠ {escape(agent_note(w))}</div>' for w in warns[-1:])
        when = (fmt_seconds(a["seconds"]) if a["seconds"] else "") if status == "done" else             ("running…" if status == "running" else "")
        rows.append(
            f'<div class="rm-agent {status}"><div class="rm-agent-icon">{icon}</div>'
            f'<div class="rm-agent-body"><div class="rm-agent-name">{name}'
            f'<span class="rm-agent-time">{when}</span></div>'
            f'<div class="rm-agent-note">{note}</div>{warn}</div></div>'
        )
    title = "Research complete" if finished else "Agents at work…"
    badge = '<span class="rm-badge green">DONE</span>' if finished else '<span class="rm-badge amber">RUNNING</span>'
    pct = 100 if finished else round(100 * done / total)
    return (
        f'<div class="rm-card"><div class="rm-pipe-head"><div><div class="rm-eyebrow">Agent pipeline</div>'
        f'<div class="rm-pipe-title">{title}</div></div>{badge}</div>'
        f'<div class="rm-progress"><div style="width:{pct}%"></div></div>'
        f'<div class="rm-pipe-count">{done} of {total} agents complete</div>'
        f'<div class="rm-agents">{"".join(rows)}</div>'
        f'<div class="rm-pipe-foot"><span>⏱ Total run time</span><b>{fmt_seconds(elapsed)}</b></div></div>'
    )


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
