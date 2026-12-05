"""Search: alt sorguları OpenAlex / Semantic Scholar / arXiv'de arar, tekrarları ayıklar, sıralar ve filtreler."""
import math
import re

import config
import rag
from state import Paper, ResearchState
from tools import arxiv_api, openalex, semantic_scholar


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _title_key(title: str) -> str:
    """Aynı makalenin farklı kaynaklardaki kopyalarını eşlemek için normalize başlık."""
    return " ".join(re.findall(r"[a-z0-9]+", title.lower()))


def _better(a: Paper, b: Paper) -> Paper:
    """İki kopyadan arXiv kimlikli / PDF'li / daha dolu olanı seçer, eksik alanları tamamlar."""
    score = lambda p: (p.paper_id.startswith("arxiv:"), bool(p.pdf_url), len(p.abstract))
    keep, other = (a, b) if score(a) >= score(b) else (b, a)
    return keep.model_copy(update={
        "pdf_url": keep.pdf_url or other.pdf_url,
        "citation_count": keep.citation_count if keep.citation_count is not None else other.citation_count,
        "year": keep.year or other.year,
        "authors": keep.authors or other.authors,
    })


def _semantic_scores(question: str, papers: list[Paper], embedder) -> list[float]:
    """Soru ile başlık+özet arasındaki kosinüs benzerliği, adaylar arasında 0-1'e ölçeklenmiş."""
    vecs = embedder.embed([f"{p.title}. {p.abstract}"[:2000] for p in papers])
    sims = vecs @ embedder.embed_query(question)
    lo, hi = float(sims.min()), float(sims.max())
    return [(float(s) - lo) / (hi - lo) if hi - lo > 1e-6 else 1.0 for s in sims]


def rank(papers_by_query: list[list[Paper]], keywords: list[str], top_k: int,
         question: str = "", embedder=None) -> list[Paper]:
    """Skor = anlamsal benzerlik + anahtar kelime örtüşmesi + birden çok listede çıkma
    + yenilik + atıf bonusu. Embedder verilmezse yalnızca sözcük örtüşmesi kullanılır.

    Tekrarlar hem paper_id hem normalize başlıkla ayıklanır (ör. oa:W.. ve s2:.. aynı makale).
    """
    merged: dict[str, Paper] = {}   # grup anahtarı -> en iyi kopya
    hits: dict[str, int] = {}
    alias: dict[str, str] = {}      # paper_id / başlık -> grup anahtarı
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
        cites = min(math.log10((p.citation_count or 0) + 1) / 3, 1.0)  # 1000+ atıf = tam puan
        p.relevance = round(semantic.get(gkey, 0.0) + lexical_weight * overlap
                            + 0.3 * (hits[gkey] - 1) + 0.2 * recency + 0.1 * cites, 4)
    ranked = sorted(merged.values(), key=lambda p: p.relevance, reverse=True)
    return ranked[:top_k]


def _safe(name: str, fn, *args) -> tuple[list[Paper], str]:
    """Bir kaynak hata verirse (limit, ağ engeli) boş döner; akış durmaz."""
    try:
        return fn(*args), ""
    except Exception as e:
        return [], f"{name} başarısız: {type(e).__name__}"


def search_node(state: ResearchState) -> dict:
    results, notes, failed = [], [], set()
    for q in state.sub_queries:
        for name, fn, arg in (
            ("openalex", openalex.search, 10),
            ("semantic_scholar", semantic_scholar.search, 10),
            ("arxiv_api", arxiv_api.search, 8),
        ):
            if name in failed:  # limit/engel veren kaynağı diğer sorgularda bekletmeden atla
                continue
            found, note = _safe(name, fn, q, arg)
            results.append(found)
            if note:
                failed.add(name)
                notes.append(note)
    try:
        embedder = rag.get_embedder()
    except Exception:  # embedding olmadan da sıralama çalışır
        embedder = None
    papers = rank(results, state.keywords, config.MAX_PAPERS, state.question, embedder)
    log = f"Search: {sum(len(r) for r in results)} sonuç -> {len(papers)} makale seçildi"
    return {"papers": papers, "log": state.log + [log] + [f"Uyarı: {n}" for n in notes]}
