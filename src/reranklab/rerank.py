"""Stage-2 cross-encoder reranking via fastembed (ONNX, no torch).

A cross-encoder reads the query and a candidate document *together* and scores their relevance
directly, unlike stage-1 retrievers that embed or index them separately. It is accurate and slow, so
it only ever sees the top ``k`` candidates from a stage-1 retriever. The model is
``Xenova/ms-marco-MiniLM-L-6-v2``: a 6-layer MiniLM trained on MS MARCO, the conventional small
CPU-friendly reranker. It downloads once (~90 MB) and is cached; nothing is sent over the network at
query time.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

from reranklab.types import ScoredDoc

MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=2)
def _get_encoder(model_name: str) -> Any:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name)


class CrossEncoderReranker:
    """Reorder a stage-1 candidate pool by cross-encoder relevance score."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Raw cross-encoder scores aligned to ``documents`` (higher is more relevant)."""
        if not documents:
            return []
        return [float(s) for s in _get_encoder(self._model_name).rerank(query, documents)]

    def rerank(
        self,
        query: str,
        candidates: list[ScoredDoc],
        content: Callable[[str], str],
        k: int,
    ) -> list[ScoredDoc]:
        """Rerank the top ``k`` of ``candidates`` (already in stage-1 order); leave the rest untouched.

        Returns the reranked top ``k`` followed by any stage-1 candidates beyond ``k``, so the result
        is a full re-ranking of the same pool and Recall@N over the pool cannot change.
        """
        head = candidates[:k]
        tail = candidates[k:]
        if not head:
            return list(candidates)
        scores = self.score(query, [content(c.doc_id) for c in head])
        rescored = [ScoredDoc(c.doc_id, s) for c, s in zip(head, scores, strict=True)]
        rescored.sort(key=lambda sd: (-sd.score, sd.doc_id))
        return rescored + list(tail)
