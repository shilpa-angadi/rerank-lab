"""Small value types shared across retrievers and the eval."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """A corpus document. ``content`` is what every retriever and the reranker actually score."""

    doc_id: str
    title: str
    text: str

    @property
    def content(self) -> str:
        return f"{self.title}\n{self.text}".strip()


@dataclass(frozen=True, slots=True)
class ScoredDoc:
    """A document id with a retriever score. Higher is more relevant."""

    doc_id: str
    score: float


@dataclass(frozen=True, slots=True)
class Query:
    """A test or dev query with its id."""

    query_id: str
    text: str
