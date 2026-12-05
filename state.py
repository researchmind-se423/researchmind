"""Ajanların paylaştığı durum (State) ve veri şemaları."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Paper(BaseModel):
    paper_id: str                       # örn. "arxiv:2301.00001"
    title: str
    authors: list[str] = []
    year: Optional[int] = None
    abstract: str = ""
    pdf_url: Optional[str] = None
    citation_count: Optional[int] = None
    source: str = "arxiv"               # arxiv | openalex | semantic_scholar
    relevance: float = 0.0


class Chunk(BaseModel):
    chunk_id: str                       # örn. "arxiv:2301.00001#method-3"
    paper_id: str
    section: str = ""
    text: str


class PaperInfo(BaseModel):
    """Reader ajanının bir makaleden çıkardığı yapısal bilgi."""
    paper_id: str
    problem: str = "belirtilmemiş"
    method: str = "belirtilmemiş"
    dataset: str = "belirtilmemiş"
    metrics: str = "belirtilmemiş"
    key_findings: str = "belirtilmemiş"
    evidence_chunk_ids: list[str] = []  # bilginin dayandığı chunk'lar


class Claim(BaseModel):
    claim_id: int
    text: str
    chunk_ids: list[str] = []           # bu iddiayı destekleyen kaynak pasajlar
    paragraph: int = 1                  # özette hangi paragrafta yer aldığı


class Verdict(BaseModel):
    claim_id: int
    label: Literal["supported", "partial", "unsupported"]
    reason: str = ""


class ResearchState(BaseModel):
    question: str
    sub_queries: list[str] = []
    keywords: list[str] = []
    papers: list[Paper] = []
    chunks: list[Chunk] = []
    infos: list[PaperInfo] = []
    comparison_table: str = ""          # markdown tablo
    draft: str = ""
    claims: list[Claim] = []
    verdicts: list[Verdict] = []
    revision_count: int = 0
    final_summary: str = ""
    log: list[str] = Field(default_factory=list)
