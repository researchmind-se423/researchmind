"""arXiv API client (requests + stdlib XML; the `arxiv` package is blocked on Windows)."""
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET

import requests

import config
from state import Paper

API_URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
_CACHE = config.CACHE_DIR / "arxiv"
_CACHE.mkdir(exist_ok=True)
_last_call = 0.0


def _text(el, path: str) -> str:
    node = el.find(path, NS)
    return re.sub(r"\s+", " ", node.text).strip() if node is not None and node.text else ""


def parse_feed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers = []
    for e in root.findall("a:entry", NS):
        m = re.search(r"arxiv\.org/abs/(.+?)(?:v\d+)?$", _text(e, "a:id"))
        if not m:
            continue
        pdf = None
        for link in e.findall("a:link", NS):
            if link.get("title") == "pdf":
                pdf = link.get("href")
        published = _text(e, "a:published")
        papers.append(
            Paper(
                paper_id=f"arxiv:{m.group(1)}",
                title=_text(e, "a:title"),
                authors=[_text(a, "a:name") for a in e.findall("a:author", NS)],
                year=int(published[:4]) if published[:4].isdigit() else None,
                abstract=_text(e, "a:summary"),
                pdf_url=pdf or f"https://arxiv.org/pdf/{m.group(1)}",
                source="arxiv",
            )
        )
    return papers


def search(query: str, max_results: int = 8) -> list[Paper]:
    """Searches arXiv. Results are cached on disk; calls are spaced at least 3 s apart."""
    global _last_call
    cache_file = _CACHE / f"{hashlib.sha256(f'{query}|{max_results}'.encode()).hexdigest()}.json"
    if cache_file.exists():
        return [Paper(**p) for p in json.loads(cache_file.read_text(encoding="utf-8"))]

    wait = 3.0 - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    resp = requests.get(API_URL, params=params, timeout=30, headers={"User-Agent": "ResearchMind-course-project"})
    _last_call = time.time()
    resp.raise_for_status()
    papers = parse_feed(resp.text)
    cache_file.write_text(json.dumps([p.model_dump() for p in papers], ensure_ascii=False), encoding="utf-8")
    return papers
