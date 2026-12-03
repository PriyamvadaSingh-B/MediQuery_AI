"""Plain data structures shared across the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PageText:
    document: str
    page: int  # 1-based physical page number of the PDF
    total_pages: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document: str
    page: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity


@dataclass(frozen=True)
class Claim:
    """One statement of an answer, with the evidence offered for it."""

    text: str
    source_id: str  # "S1", "S2", ...
    quote: str
    supported: bool = False
    reason: str = ""


@dataclass(frozen=True)
class Citation:
    source_id: str
    document: str
    page: int
    quote: str
    score: float


@dataclass
class Answer:
    question: str
    text: str
    status: str  # "answered" | "partial" | "abstained"
    claims: list[Claim] = field(default_factory=list)
    rejected_claims: list[Claim] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    search_query: str = ""
    abstain_reason: str = ""
    latency_s: float = 0.0
    retrieval_s: float = 0.0

    @property
    def abstained(self) -> bool:
        return self.status == "abstained"
