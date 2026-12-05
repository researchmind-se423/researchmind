"""Planner: araştırma sorusunu alt sorgulara ve anahtar kelimelere böler."""
import llm
from state import ResearchState

SYSTEM = (
    "You are a research planning assistant. Given a research question, produce search queries "
    "for academic search engines (OpenAlex, Semantic Scholar, arXiv). Queries must be in English, short (3-8 words), and cover different "
    "aspects of the question."
)


def planner_node(state: ResearchState) -> dict:
    prompt = (
        f"Research question: {state.question}\n\n"
        'Return JSON: {"sub_queries": [3 to 4 distinct search queries], '
        '"keywords": [5 to 8 important keywords]}'
    )
    try:
        data = llm.generate_json(prompt, SYSTEM)
    except ValueError:  # bozuk JSON -> soruyu olduğu gibi kullan
        data = {}
    if not isinstance(data, dict):
        data = {}
    sub_queries = [q for q in data.get("sub_queries", []) if isinstance(q, str) and q.strip()][:4]
    keywords = [k for k in data.get("keywords", []) if isinstance(k, str) and k.strip()][:8]
    if not sub_queries:  # LLM boş döndürürse soruyu olduğu gibi kullan
        sub_queries = [state.question]
    return {
        "sub_queries": sub_queries,
        "keywords": keywords,
        "log": state.log + [f"Planner: {len(sub_queries)} alt sorgu, {len(keywords)} anahtar kelime"],
    }
