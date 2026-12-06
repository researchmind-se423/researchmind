"""The state shared by the agents, and the data schemas."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

NOT_STATED = "not stated"


class Paper(BaseModel):
    paper_id: str                       # e.g. "arxiv:2301.00001"
    title: str
    authors: list[str] = []
    year: Optional[int] = None
    abstract: str = ""
    pdf_url: Optional[str] = None
    citation_count: Optional[int] = None
    source: str = "arxiv"               # arxiv | openalex | semantic_scholar
    relevance: float = 0.0


class Chunk(BaseModel):
    chunk_id: str                       # e.g. "arxiv:2301.00001#method-3"
    paper_id: str
    section: str = ""
    text: str


class PaperInfo(BaseModel):
    """Structured information the Reader agent extracts from one paper."""
    paper_id: str
    problem: str = NOT_STATED
    method: str = NOT_STATED
    dataset: str = NOT_STATED
    metrics: str = NOT_STATED
    key_findings: str = NOT_STATED
    evidence_chunk_ids: list[str] = []  # chunks the information is based on


class Claim(BaseModel):
    claim_id: int
    text: str
    chunk_ids: list[str] = []           # source passages that back this claim
    paragraph: int = 1                  # paragraph number within its section
    section: str = ""                   # summary section the claim belongs to


class Verdict(BaseModel):
    claim_id: int
    label: Literal["supported", "partial", "unsupported"]
    reason: str = ""


class ResearchState(BaseModel):
    question: str
    sub_queries: list[str] = []
    keywords: list[str] = []
    papers: list[Paper] = []
    user_papers: list[Paper] = []      # the user's own sources, always kept by Search
    chunks: list[Chunk] = []
    infos: list[PaperInfo] = []
    comparison_table: str = ""          # markdown table
    draft: str = ""
    claims: list[Claim] = []
    verdicts: list[Verdict] = []
    revision_count: int = 0
    final_summary: str = ""
    log: list[str] = Field(default_factory=list)
