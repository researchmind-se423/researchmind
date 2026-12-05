"""LangGraph iş akışı.

Planner -> Search -> Ingest -> Reader -> Comparison -> Writer -> Critic
                                                          ^          |
                                                          +-- revise-+  (en fazla MAX_REVISIONS)
"""
from langgraph.graph import END, START, StateGraph

from agents.comparison import comparison_node
from agents.critic import critic_node, route_after_critic
from agents.planner import planner_node
from agents.reader import ingest_node, reader_node
from agents.search import search_node
from agents.writer import writer_node
from state import ResearchState


def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("planner", planner_node)
    g.add_node("search", search_node)
    g.add_node("ingest", ingest_node)
    g.add_node("reader", reader_node)
    g.add_node("comparison", comparison_node)
    g.add_node("writer", writer_node)
    g.add_node("critic", critic_node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "search")
    g.add_edge("search", "ingest")
    g.add_edge("ingest", "reader")
    g.add_edge("reader", "comparison")
    g.add_edge("comparison", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"revise": "writer", "done": END})
    return g.compile()


def run(question: str) -> ResearchState:
    result = build_graph().invoke(ResearchState(question=question))
    return ResearchState(**result)
