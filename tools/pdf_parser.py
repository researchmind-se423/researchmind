"""PDF download, text extraction (PyMuPDF), section splitting and chunking.

GROBID is not used because it needs a Java server; section headings are found with simple rules.
If the PDF cannot be downloaded or yields no text, the paper's abstract is used as a single chunk.
"""
import hashlib
import re
from pathlib import Path

import requests

import config
from state import Chunk, Paper

_CACHE = config.CACHE_DIR / "pdf"
_CACHE.mkdir(exist_ok=True)
MAX_PDF_BYTES = 30 * 1024 * 1024
CHUNK_CHARS = 1200      # about 250-300 words
OVERLAP_CHARS = 200

# Section names common in academic papers (numbered or not).
_KNOWN = (
    "abstract|introduction|background|related work|related works|preliminaries|method|methods|"
    "methodology|approach|proposed method|model|architecture|experiments|experimental setup|"
    "experimental results|evaluation|results|results and discussion|discussion|analysis|ablation study|"
    "ablation studies|limitations|conclusion|conclusions|conclusion and future work|future work|"
    "references|bibliography|acknowledgments|acknowledgements|appendix"
)
_HEADING = re.compile(
    rf"^\s*(?:(?:\d+|[IVX]+)\.?\s+)?((?:{_KNOWN})|(?:[A-Z][A-Za-z\- ]{{2,50}}))\s*$"
)
_NUMBERED = re.compile(r"^\s*(\d+|[IVX]+)\.?\s+[A-Z]")
_STOP = {"references", "bibliography", "acknowledgments", "acknowledgements", "appendix"}


def _pdf_path(paper_id: str) -> Path:
    return _CACHE / f"{hashlib.sha256(paper_id.encode()).hexdigest()[:24]}.pdf"


def download(paper: Paper) -> Path | None:
    """Downloads the PDF (cached on disk). Returns None on failure instead of raising."""
    if not paper.pdf_url:
        return None
    path = _pdf_path(paper.paper_id)
    if path.exists():
        return path
    try:
        resp = requests.get(
            paper.pdf_url, timeout=40, stream=True,
            headers={"User-Agent": "ResearchMind-course-project"},
        )
        resp.raise_for_status()
        data = b""
        for part in resp.iter_content(64 * 1024):
            data += part
            if len(data) > MAX_PDF_BYTES:
                return None
    except requests.RequestException:
        return None
    if not data.startswith(b"%PDF"):  # some "pdf_url"s are actually HTML landing pages
        return None
    path.write_bytes(data)
    return path


def _is_heading(line: str) -> str | None:
    """If the line is a section heading, returns its normalised name."""
    if len(line) > 60 or line.endswith((".", ",", ";", ":")):
        return None
    m = _HEADING.match(line)
    if not m:
        return None
    name = m.group(1).strip()
    known = re.fullmatch(_KNOWN, name.lower()) is not None
    if not known:
        # Unknown heading: must be numbered, short and in Title Case (like "3 Our Framework").
        # Line wraps like "2 MRI images and the annotations include the same" are rejected.
        words = [w for w in name.split() if len(w) > 3]
        capitalized = sum(w[0].isupper() for w in words)
        if not _NUMBERED.match(line) or len(name.split()) > 6 or capitalized < max(1, len(words) * 0.6):
            return None
    return name.lower()


def extract_sections(pdf_path: Path) -> list[tuple[str, str]]:
    """Extracts a list of (section, text) from the PDF; References and everything after are dropped."""
    import pymupdf as fitz  # loaded only when needed

    with fitz.open(pdf_path) as doc:
        lines = [ln.strip() for page in doc for ln in page.get_text("text").splitlines()]

    sections: list[tuple[str, list[str]]] = [("body", [])]
    for ln in lines:
        if not ln:
            continue
        name = _is_heading(ln)
        if name:
            if name in _STOP:
                break
            sections.append((name, []))
        else:
            sections[-1][1].append(ln)

    out = []
    for name, body in sections:
        text = " ".join(body)
        text = re.sub(r"-\s+(?=[a-z])", "", text)  # join words hyphenated at line ends
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) >= 200:
            out.append((name, text))
    return out


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Splits text at sentence boundaries into ~size-character pieces that overlap by `overlap`."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > size:
            chunks.append(cur)
            cur = cur[-overlap:].split(" ", 1)[-1] if overlap else ""
        cur = f"{cur} {s}".strip()
        while len(cur) > size * 1.5:  # very long text without full stops
            chunks.append(cur[:size])
            cur = cur[size - overlap:]
    if cur:
        chunks.append(cur)
    return chunks


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "body"


def abstract_chunk(paper: Paper) -> list[Chunk]:
    if not paper.abstract:
        return []
    return [Chunk(chunk_id=f"{paper.paper_id}#abstract-0", paper_id=paper.paper_id,
                  section="abstract", text=paper.abstract)]


def chunk_paper(paper: Paper) -> tuple[list[Chunk], str]:
    """Splits a paper into chunks. The second value tells the source: 'pdf' or 'abstract'."""
    path = download(paper)
    sections = []
    if path:
        try:
            sections = extract_sections(path)
        except Exception:  # broken / encrypted PDF
            sections = []
    if not sections:
        return abstract_chunk(paper), "abstract"

    chunks = abstract_chunk(paper)  # the abstract is always the first chunk: short and dense
    counters: dict[str, int] = {}   # avoid chunk_id clashes between two sections with the same name
    for name, text in sections:
        if name == "abstract" and chunks:
            continue
        slug = _slug(name)
        for part in split_text(text):
            i = counters.get(slug, 0)
            counters[slug] = i + 1
            chunks.append(Chunk(chunk_id=f"{paper.paper_id}#{slug}-{i}",
                                paper_id=paper.paper_id, section=name, text=part))
    return chunks, "pdf"
