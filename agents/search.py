"""Search: alt sorguları arXiv'de arar, tekrarları ayıklar, sıralar ve filtreler."""
import re

import config
from state import Paper, ResearchState
from tools import arxiv_api, openalex, semantic_scholar


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def rank(papers_by_query: list[list[Paper]], keywords: list[str], top_k: int) -> list[Paper]:
    """Skor = anahtar kelime örtüşmesi + birden çok sorguda çıkma bonusu + yenilik bonusu."""
    merged: dict[str, Paper] = {}
    hits: dict[str, int] = {}
    for results in papers_by_query:
        for p in results:
            merged.setdefault(p.paper_id, p)
            hits[p.paper_id] = hits.get(p.paper_id, 0) + 1

    kw = set()
    for k in keywords:
        kw |= _tokens(k)

    for pid, p in merged.items():
        text = _tokens(p.title) | _tokens(p.abstract)
        overlap = len(kw & text) / len(kw) if kw else 0.0
        recency = min(max((p.year or 2000) - 2015, 0), 10) / 10
        p.relevance = round(overlap + 0.3 * (hits[pid] - 1) + 0.2 * recency, 4)
    ranked = sorted(merged.values(), key=lambda p: p.relevance, reverse=True)
    return ranked[:top_k]


def _safe(name: str, fn, *args) -> tuple[list[Paper], str]:
    """Bir kaynak hata verirse (limit, ağ engeli) boş döner; akış durmaz."""
    try:
        return fn(*args), ""
    except Exception as e:
        return [], f"{name} başarısız: {type(e).__name__}"


def search_node(state: ResearchState) -> dict:
    results, notes = [], []
    for q in state.sub_queries:
        for name, fn, arg in (
            ("openalex", openalex.search, 10),
            ("semantic_scholar", semantic_scholar.search, 10),
            ("arxiv_api", arxiv_api.search, 8),
        ):
            found, note = _safe(name, fn, q, arg)
            results.append(found)
            if note and note not in notes:
                notes.append(note)
    papers = rank(results, state.keywords, config.MAX_PAPERS)
    log = f"Search: {sum(len(r) for r in results)} sonuç -> {len(papers)} makale seçildi"
    return {"papers": papers, "log": state.log + [log] + [f"Uyarı: {n}" for n in notes]}
