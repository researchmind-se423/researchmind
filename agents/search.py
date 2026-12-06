"""Search: runs the sub-queries on OpenAlex / Semantic Scholar / arXiv, removes duplicates, ranks and filters."""
import math
import re
from concurrent.futures import ThreadPoolExecutor

import config
import rag
from state import Paper, ResearchState
from tools import arxiv_api, openalex, semantic_scholar


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _title_key(title: str) -> str:
    """Normalised title, used to match copies of the same paper from different sources."""
    return " ".join(re.findall(r"[a-z0-9]+", title.lower()))


def _better(a: Paper, b: Paper) -> Paper:
    """Of two copies, keeps the one with an arXiv id / a PDF / more data, and fills its missing fields."""
    score = lambda p: (p.paper_id.startswith("arxiv:"), bool(p.pdf_url), len(p.abstract))
    keep, other = (a, b) if score(a) >= score(b) else (b, a)
    return keep.model_copy(update={
        "pdf_url": keep.pdf_url or other.pdf_url,
        "citation_count": keep.citation_count if keep.citation_count is not None else other.citation_count,
        "year": keep.year or other.year,
        "authors": keep.authors or other.authors,
    })


def _semantic_scores(question: str, papers: list[Paper], embedder) -> list[float]:
    """Cosine similarity between the question and title+abstract, scaled to 0-1 across the candidates."""
    vecs = embedder.embed([f"{p.title}. {p.abstract}"[:2000] for p in papers])
    sims = vecs @ embedder.embed_query(question)
    lo, hi = float(sims.min()), float(sims.max())
    return [(float(s) - lo) / (hi - lo) if hi - lo > 1e-6 else 1.0 for s in sims]


def rank(papers_by_query: list[list[Paper]], keywords: list[str], top_k: int,
         question: str = "", embedder=None) -> list[Paper]:
    """Score = semantic similarity + keyword overlap + appearing in several result lists
    + recency + citation bonus. Without an embedder only keyword overlap is used.

    Duplicates are removed by paper_id and by normalised title (e.g. oa:W.. and s2:.. of the same paper).
    """
    merged: dict[str, Paper] = {}   # group key -> best copy
    hits: dict[str, int] = {}
    alias: dict[str, str] = {}      # paper_id / title -> group key
    for results in papers_by_query:
        for p in results:
            tkey = "t:" + _title_key(p.title)
            gkey = alias.get(p.paper_id) or alias.get(tkey) or p.paper_id
            alias[p.paper_id] = alias[tkey] = gkey
            merged[gkey] = _better(merged[gkey], p) if gkey in merged else p
            hits[gkey] = hits.get(gkey, 0) + 1

    kw = set()
    for k in keywords:
        kw |= _tokens(k)

    semantic = {}
    if question and embedder is not None and merged:
        keys = list(merged)
        semantic = dict(zip(keys, _semantic_scores(question, [merged[k] for k in keys], embedder)))
    lexical_weight = 0.5 if semantic else 1.0

    for gkey, p in merged.items():
        text = _tokens(p.title) | _tokens(p.abstract)
        overlap = len(kw & text) / len(kw) if kw else 0.0
        recency = min(max((p.year or 2000) - 2015, 0), 10) / 10
        cites = min(math.log10((p.citation_count or 0) + 1) / 3, 1.0)  # 1000+ citations = full score
        p.relevance = round(semantic.get(gkey, 0.0) + lexical_weight * overlap
                            + 0.3 * (hits[gkey] - 1) + 0.2 * recency + 0.1 * cites, 4)
    ranked = sorted(merged.values(), key=lambda p: p.relevance, reverse=True)
    return ranked[:top_k]


def _safe(name: str, fn, *args) -> tuple[list[Paper], str]:
    """If a source fails (rate limit, network block) it returns nothing; the pipeline goes on."""
    try:
        return fn(*args), ""
    except Exception as e:
        return [], f"{name} failed: {type(e).__name__}"


def _search_source(name: str, fn, arg, queries: list[str]) -> tuple[list[list[Paper]], str]:
    """Runs every sub-query on one source, in order. After a failure (rate limit, network block)
    the source is skipped for the remaining queries."""
    results = []
    for q in queries:
        found, note = _safe(name, fn, q, arg)
        if note:
            return results + [[] for _ in queries[len(results):]], note
        results.append(found)
    return results, ""


def search_node(state: ResearchState) -> dict:
    """The three sources are searched at the same time; each runs its own sub-queries one after
    another, so arXiv's 3-second spacing still holds."""
    sources = (("openalex", openalex.search, 10),
               ("semantic_scholar", semantic_scholar.search, 10),
               ("arxiv_api", arxiv_api.search, 8))
    queries = list(state.sub_queries)
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        per_source = list(pool.map(lambda s: _search_source(*s, queries), sources))
    # Same order as a sequential search (query by query, source by source), so ranking is unchanged.
    results = [per_source[s][0][i] for i in range(len(queries)) for s in range(len(sources))]
    notes = [note for _, note in per_source if note]
    try:
        embedder = rag.get_embedder()
    except Exception:  # ranking also works without embeddings
        embedder = None
    papers = rank(results, state.keywords, config.MAX_PAPERS, state.question, embedder)
    log = f"Search: {sum(len(r) for r in results)} results -> {len(papers)} papers selected"
    if state.user_papers:  # the user's own sources come first and are always kept
        papers = state.user_papers + papers
        log += f", plus {len(state.user_papers)} of your sources"
    return {"papers": papers, "log": state.log + [log] + [f"Warning: {n}" for n in notes]}
