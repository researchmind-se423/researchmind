"""OpenAlex API client: free, no key needed, gives open-access PDF links."""
import hashlib
import json
import re
import time

import requests

import config
from state import Paper

API_URL = "https://api.openalex.org/works"
SELECT = "id,title,publication_year,cited_by_count,abstract_inverted_index,authorships,locations,best_oa_location"
_CACHE = config.CACHE_DIR / "openalex"
_CACHE.mkdir(exist_ok=True)


def _abstract(inverted: dict | None) -> str:
    """OpenAlex gives abstracts as {word: [positions]}; turns that into plain text."""
    if not inverted:
        return ""
    words = {pos: w for w, positions in inverted.items() for pos in positions}
    return " ".join(words[i] for i in sorted(words))


def to_paper(w: dict) -> Paper | None:
    title = (w.get("title") or "").strip()
    abstract = _abstract(w.get("abstract_inverted_index"))
    if not title or not abstract:
        return None

    arxiv_id, pdf = None, None
    for loc in w.get("locations") or []:
        url = loc.get("landing_page_url") or ""
        m = re.search(r"arxiv\.org/abs/([^\s?#]+?)(?:v\d+)?$", url)
        if m:
            arxiv_id = m.group(1)
        if not pdf and loc.get("pdf_url"):
            pdf = loc["pdf_url"]
    best = (w.get("best_oa_location") or {}).get("pdf_url")

    short_id = w["id"].rsplit("/", 1)[-1]
    if arxiv_id:
        paper_id, pdf_url = f"arxiv:{arxiv_id}", f"https://arxiv.org/pdf/{arxiv_id}"
    else:
        paper_id, pdf_url = f"oa:{short_id}", best or pdf
    return Paper(
        paper_id=paper_id,
        title=title,
        authors=[(a.get("author") or {}).get("display_name", "") for a in w.get("authorships") or []][:10],
        year=w.get("publication_year"),
        abstract=abstract,
        pdf_url=pdf_url,
        citation_count=w.get("cited_by_count"),
        source="openalex",
    )


def search(query: str, limit: int = 10) -> list[Paper]:
    cache_file = _CACHE / f"{hashlib.sha256(f'{query}|{limit}'.encode()).hexdigest()}.json"
    if cache_file.exists():
        return [Paper(**p) for p in json.loads(cache_file.read_text(encoding="utf-8"))]
    for attempt in range(3):  # temporary limit (429) / server error (5xx) -> wait and retry
        try:
            params = {"search": query, "per-page": limit, "select": SELECT}
            if config.OPENALEX_MAILTO:
                params["mailto"] = config.OPENALEX_MAILTO
            resp = requests.get(
                API_URL,
                params=params,
                headers={"User-Agent": "ResearchMind-course-project"},
                timeout=30,
            )
        except requests.ConnectionError:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
            continue
        if (resp.status_code == 429 or resp.status_code >= 500) and attempt < 2:
            time.sleep(2 * (attempt + 1))
            continue
        resp.raise_for_status()
        break
    papers = [p for p in (to_paper(w) for w in resp.json().get("results", [])) if p]
    cache_file.write_text(json.dumps([p.model_dump() for p in papers], ensure_ascii=False), encoding="utf-8")
    return papers
