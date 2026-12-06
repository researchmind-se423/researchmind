"""LangGraph workflow.

Planner -> Search -> Ingest -> Reader -> Comparison -> Writer -> Critic
                                                          ^          |
                                                          +-- revise-+  (at most MAX_REVISIONS)
"""
from langgraph.graph import END, START, StateGraph

from agents.comparison import comparison_node
from agents.critic import critic_node, route_after_critic
from agents.planner import planner_node
from agents.reader import ingest_node, reader_node
from agents.search import search_node
from agents.writer import writer_node
from state import Paper, ResearchState


NODES = (("planner", planner_node), ("search", search_node), ("ingest", ingest_node),
         ("reader", reader_node), ("comparison", comparison_node), ("writer", writer_node))


def build_graph(start: str = "planner"):
    """The full workflow, or the part of it from `start` on:
    "ingest" when the papers are given (the user's own sources only), "comparison" to rewrite the
    summary after new papers were read (see add_sources)."""
    names = [n for n, _ in NODES]
    g = StateGraph(ResearchState)
    for name, fn in NODES[names.index(start):]:
        g.add_node(name, fn)
    g.add_node("critic", critic_node)
    chain = names[names.index(start):] + ["critic"]
    g.add_edge(START, chain[0])
    for a, b in zip(chain, chain[1:]):
        g.add_edge(a, b)
    g.add_conditional_edges("critic", route_after_critic, {"revise": "writer", "done": END})
    return g.compile()


def add_sources(state: ResearchState, new: list[Paper]) -> ResearchState:
    """Reads the user's new sources (ingest + Reader for those papers only) and returns the run's
    state with them added and the summary cleared, ready for build_graph("comparison")."""
    known = {p.paper_id for p in state.papers}
    new = [p for p in new if p.paper_id not in known]
    if not new:
        return state
    sub = ResearchState(question=state.question, papers=new)
    ingested = ingest_node(sub)
    read = reader_node(sub.model_copy(update={"chunks": ingested.get("chunks", [])}))
    return state.model_copy(update={
        "papers": state.papers + new,
        "user_papers": state.user_papers + new,
        "chunks": state.chunks + ingested.get("chunks", []),
        "infos": state.infos + read.get("infos", []),
        "comparison_table": "", "draft": "", "claims": [], "verdicts": [], "revision_count": 0,
        "final_summary": "",
        "log": state.log + [f"Sources: {len(new)} of your sources added"] + ingested["log"] + read["log"],
    })


def run(question: str) -> ResearchState:
    result = build_graph().invoke(ResearchState(question=question))
    return ResearchState(**result)
