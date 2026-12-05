"""Runs the LangGraph workflow and keeps per-agent progress (status, seconds, log lines) that an
interface can show while the agents work. Shared by the web API; no UI code here."""
import time
from typing import Callable

import graph
from state import ResearchState

ORDER = ["planner", "search", "ingest", "reader", "comparison", "writer", "critic"]


def new_agents() -> dict:
    return {node: {"status": "waiting", "seconds": 0.0, "lines": []} for node in ORDER}


def run(state: ResearchState, start: str = "planner",
        on_update: Callable[[dict, float], None] = lambda agents, elapsed: None) -> tuple[ResearchState, float, dict]:
    """Runs the graph from `start`; calls on_update(agents, elapsed) after every agent."""
    agents = new_agents()
    for node in ORDER[:ORDER.index(start)]:  # steps not needed (the user's own sources only)
        agents[node].update(status="done", lines=[f"{node.title()}: skipped, your sources only"])
    agents[start]["status"] = "running"
    begin = last = time.time()
    on_update(agents, 0.0)
    values, seen = None, len(state.log)
    for mode, chunk in graph.build_graph(start).stream(state, stream_mode=["updates", "values"]):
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
        on_update(agents, now - begin)
    elapsed = time.time() - begin
    on_update(agents, elapsed)
    return ResearchState(**values), elapsed, agents
