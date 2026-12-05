"""Semantic Scholar Graph API client. Works without a key too (shared, low rate limit)."""
import hashlib
import json
import time

import requests

import config
from state import Paper

API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,year,abstract,authors,externalIds,openAccessPdf,citationCount"
_CACHE = config.CACHE_DIR / "s2"
_CACHE.mkdir(exist_ok=True)


def to_paper(item: dict) -> Paper | None:
    if not item.get("title"):
        return None
    ext = item.get("externalIds") or {}
    arxiv_id = ext.get("ArXiv")
    oa = (item.get("openAccessPdf") or {}).get("url")
    if arxiv_id:
        paper_id, pdf = f"arxiv:{arxiv_id}", f"https://arxiv.org/pdf/{arxiv_id}"
    else:
        paper_id, pdf = f"s2:{item['paperId']}", oa
    return Paper(
        paper_id=paper_id,
        title=item["title"].strip(),
        authors=[a.get("name", "") for a in item.get("authors") or []],
        year=item.get("year"),
        abstract=(item.get("abstract") or "").strip(),
        pdf_url=pdf or oa,
        citation_count=item.get("citationCount"),
        source="semantic_scholar",
    )


def search(query: str, limit: int = 10) -> list[Paper]:
    cache_file = _CACHE / f"{hashlib.sha256(f'{query}|{limit}'.encode()).hexdigest()}.json"
    if cache_file.exists():
        return [Paper(**p) for p in json.loads(cache_file.read_text(encoding="utf-8"))]

    headers = {"User-Agent": "ResearchMind-course-project"}
    if config.SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = config.SEMANTIC_SCHOLAR_API_KEY
    params = {"query": query, "limit": limit, "fields": FIELDS}
    # The shared keyless limit is almost always exhausted: give up quickly instead of waiting long.
    attempts = 4 if config.SEMANTIC_SCHOLAR_API_KEY else 2
    for attempt in range(attempts):  # 429 (limit) durumunda bekleyip tekrar dene
        resp = requests.get(API_URL, params=params, headers=headers, timeout=30)
        if resp.status_code == 429:
            if attempt < attempts - 1:
                time.sleep(3 * (attempt + 1) if config.SEMANTIC_SCHOLAR_API_KEY else 1)
            continue
        resp.raise_for_status()
        break
    else:
        raise RuntimeError("Semantic Scholar rate limit exceeded")

    papers = [p for p in (to_paper(i) for i in resp.json().get("data", [])) if p and p.abstract]
    cache_file.write_text(json.dumps([p.model_dump() for p in papers], ensure_ascii=False), encoding="utf-8")
    return papers
