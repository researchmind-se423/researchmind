"""PDF indirme, metin çıkarma (PyMuPDF), bölümlere ayırma ve chunk'lama.

GROBID Java sunucusu gerektirdiği için kullanılmıyor; bölüm başlıkları basit kurallarla bulunur.
PDF indirilemezse ya da metin çıkmazsa makalenin özeti tek chunk olarak kullanılır.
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
CHUNK_CHARS = 1200      # yaklaşık 250-300 kelime
OVERLAP_CHARS = 200

# Akademik makalelerde sık görülen bölüm adları (numaralı ya da numarasız).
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
    """PDF'i indirir (diske cache'ler). Başarısızsa None döner, hata fırlatmaz."""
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
    if not data.startswith(b"%PDF"):  # bazı "pdf_url"ler aslında HTML giriş sayfası
        return None
    path.write_bytes(data)
    return path


def _is_heading(line: str) -> str | None:
    """Satır bir bölüm başlığıysa normalize adını döndürür."""
    if len(line) > 60 or line.endswith((".", ",", ";", ":")):
        return None
    m = _HEADING.match(line)
    if not m:
        return None
    name = m.group(1).strip()
    known = re.fullmatch(_KNOWN, name.lower()) is not None
    if not known:
        # Bilinmeyen başlık: numaralı, kısa ve "Title Case" olmalı ("3 Our Framework" gibi).
        # "2 MRI images and the annotations include the same" gibi satır kaymaları elenir.
        words = [w for w in name.split() if len(w) > 3]
        capitalized = sum(w[0].isupper() for w in words)
        if not _NUMBERED.match(line) or len(name.split()) > 6 or capitalized < max(1, len(words) * 0.6):
            return None
    return name.lower()


def extract_sections(pdf_path: Path) -> list[tuple[str, str]]:
    """PDF'ten (bölüm, metin) listesi çıkarır; Kaynakça ve sonrası atılır."""
    import pymupdf as fitz  # yalnızca gerektiğinde yüklenir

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
        text = re.sub(r"-\s+(?=[a-z])", "", text)  # satır sonu tirelemesini birleştir
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) >= 200:
            out.append((name, text))
    return out


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Metni cümle sınırlarına göre ~size karakterlik, overlap kadar örtüşen parçalara böler."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > size:
            chunks.append(cur)
            cur = cur[-overlap:].split(" ", 1)[-1] if overlap else ""
        cur = f"{cur} {s}".strip()
        while len(cur) > size * 1.5:  # nokta içermeyen çok uzun metinler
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
    """Makaleyi chunk'lara böler. İkinci değer kaynağı belirtir: 'pdf' ya da 'abstract'."""
    path = download(paper)
    sections = []
    if path:
        try:
            sections = extract_sections(path)
        except Exception:  # bozuk / şifreli PDF
            sections = []
    if not sections:
        return abstract_chunk(paper), "abstract"

    chunks = abstract_chunk(paper)  # özet her zaman ilk chunk: kısa ve yoğun bilgi
    counters: dict[str, int] = {}   # aynı adlı iki bölümde chunk_id çakışmasın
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
