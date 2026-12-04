"""LangGraph iş akışı. Adım 1: Planner -> Search -> Writer."""
from langgraph.graph import END, START, StateGraph

from agents.planner import planner_node
from agents.search import search_node
from agents.writer import writer_node
from state import ResearchState


def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("planner", planner_node)
    g.add_node("search", search_node)
    g.add_node("writer", writer_node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "search")
    g.add_edge("search", "writer")
    g.add_edge("writer", END)
    return g.compile()


def run(question: str) -> ResearchState:
    result = build_graph().invoke(ResearchState(question=question))
    return ResearchState(**result)
