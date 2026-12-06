"""The user's own sources: uploaded PDFs and links to PDFs (arXiv, a DOI that resolves to a PDF, or
any direct PDF URL). Each becomes a `Paper` with a "user:" id; its PDF is stored in the PDF cache,
so the normal ingest step (`pdf_parser.chunk_paper`) reads it like any other paper.
"""
import hashlib
import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests

from state import Paper
from tools import pdf_parser

SOURCE = "your source"
_ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?$|^(\d{4}\.\d{4,5}(?:v\d+)?)$")
_DOI = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/\S+)$")


def is_user(paper_id: str) -> bool:
    return paper_id.startswith("user:")


def _largest_text(page) -> str:
    """The title guessed from the first page: the text set in the largest font (often the title)."""
    spans = [(round(s["size"], 1), s["text"].strip()) for b in page.get_text("dict").get("blocks", [])
             for line in b.get("lines", []) if line.get("dir", (1, 0))[0] > 0.9  # skip arXiv's sideways stamp
             for s in line.get("spans", []) if s["text"].strip()]
    if not spans:
        return ""
    sizes = [size for size, _ in spans]
    biggest = max(sizes)
    if biggest <= max(set(sizes), key=sizes.count):  # nothing stands out from the body text
        return ""
    title = re.sub(r"\s+", " ", " ".join(t for size, t in spans if size == biggest)).strip()
    return title[:200] if len(title.split()) >= 3 else ""


def _meta(path: Path) -> tuple[str, list[str], str]:
    """Title, authors and an abstract-like opening from the PDF (empty strings if unknown)."""
    import pymupdf as fitz

    with fitz.open(path) as doc:
        meta = doc.metadata or {}
        first = doc[0].get_text("text") if len(doc) else ""
        title = (meta.get("title") or "").strip()
        if len(title) < 8 or title.lower().startswith(("microsoft word", "untitled")) or \
                title.endswith((".pdf", ".docx")):
            title = _largest_text(doc[0]) if len(doc) else ""
    authors = [a.strip() for a in re.split(r"[;,]| and ", meta.get("author") or "") if a.strip()][:8]
    try:
        sections = dict(pdf_parser.extract_sections(path))
    except Exception:
        sections = {}
    opening = sections.get("abstract") or re.sub(r"\s+", " ", first)
    return title, authors, opening[:1500]


def _paper(data: bytes, fallback_title: str, url: str | None = None) -> Paper:
    if not data.startswith(b"%PDF"):
        raise ValueError("This is not a PDF file.")
    if len(data) > pdf_parser.MAX_PDF_BYTES:
        raise ValueError("The PDF is larger than 30 MB.")
    paper_id = "user:" + hashlib.sha256(data).hexdigest()[:12]
    path = pdf_parser._pdf_path(paper_id)
    path.write_bytes(data)
    try:
        title, authors, opening = _meta(path)
    except Exception:  # broken or encrypted PDF
        path.unlink(missing_ok=True)
        raise ValueError("The PDF could not be read (broken or encrypted).")
    return Paper(paper_id=paper_id, title=title or fallback_title, authors=authors, abstract=opening,
                 pdf_url=url, source=SOURCE)


def from_upload(filename: str, data: bytes) -> Paper:
    """An uploaded PDF. ValueError with a readable message if it cannot be used."""
    name = re.sub(r"[_\-]+", " ", Path(filename).stem).strip() or "Uploaded paper"
    return _paper(data, name)


def pdf_link(link: str) -> str:
    """The URL to download: arXiv abs pages and ids become PDF links, DOIs go through doi.org."""
    link = link.strip()
    m = _ARXIV.search(link)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1) or m.group(2)}"
    m = _DOI.match(link)
    if m:
        return f"https://doi.org/{m.group(1)}"
    if not link.startswith(("http://", "https://")):
        raise ValueError("Paste an arXiv link or id, a DOI, or a direct link to a PDF.")
    return link


def _public(url: str) -> bool:
    """True if every address the host resolves to is on the public internet: a pasted link must not
    make the server fetch something from this machine or the local network."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except OSError:
        return False
    return all(ipaddress.ip_address(info[4][0].split("%")[0]).is_global for info in infos)


def _fetch(url: str) -> bytes:
    """Downloads a PDF: redirects are followed one by one and each hop is checked; the size is capped."""
    headers = {"User-Agent": "ResearchMind-course-project"}
    for _ in range(6):
        if not _public(url):
            raise ValueError("Only links to public websites can be added.")
        resp = requests.get(url, timeout=40, headers=headers, stream=True, allow_redirects=False)
        if resp.is_redirect and resp.headers.get("location"):
            url = urljoin(url, resp.headers["location"])
            resp.close()
            continue
        resp.raise_for_status()
        data = bytearray()
        for block in resp.iter_content(64 * 1024):
            data += block
            if len(data) > pdf_parser.MAX_PDF_BYTES:
                resp.close()
                raise ValueError("The PDF is larger than 30 MB.")
        return bytes(data)
    raise ValueError("The link redirects too many times.")


def from_link(link: str) -> Paper:
    url = pdf_link(link)
    try:
        data = _fetch(url)
    except requests.RequestException as e:
        raise ValueError(f"The link could not be downloaded ({type(e).__name__}).")
    if not data.startswith(b"%PDF"):
        raise ValueError("The link does not lead to a PDF (it may be a landing page). Download the PDF and upload it.")
    title = url.rstrip("/").rsplit("/", 1)[-1] or "Linked paper"
    return _paper(data, title, url=url)
