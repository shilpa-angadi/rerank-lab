"""Hybrid retrieval by weighted Reciprocal Rank Fusion (RRF) of BM25 and dense.

RRF fuses two rankings by rank, not by raw score, so BM25's unbounded scores and cosine's [-1, 1]
never have to be put on the same scale. The one knob is ``alpha``, the weight on the dense ranking
(BM25 gets ``1 - alpha``). ``alpha`` is chosen on a dev split of queries in ``tune.py`` and then
frozen, never fitted on the test queries that produce the headline numbers.
"""

from __future__ import annotations

from reranklab.bm25 import BM25Index
from reranklab.dense import DenseIndex
from reranklab.types import ScoredDoc

RRF_C = 60  # the standard RRF constant (Cormack et al., 2009)
FUSE_DEPTH = 200  # how deep each ranking is read before fusion


def _ranks(scored: dict[str, float], depth: int) -> dict[str, int]:
    ordered = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:depth]
    return {doc_id: rank for rank, (doc_id, _) in enumerate(ordered, start=1)}


class HybridRetriever:
    """Weighted RRF over a shared BM25 and dense index."""

    def __init__(
        self,
        bm25: BM25Index,
        dense: DenseIndex,
        *,
        alpha: float,
        rrf_c: int = RRF_C,
        fuse_depth: int = FUSE_DEPTH,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self._bm25 = bm25
        self._dense = dense
        self._alpha = alpha
        self._c = rrf_c
        self._depth = fuse_depth

    @property
    def alpha(self) -> float:
        return self._alpha

    def score_map(self, query: str) -> dict[str, float]:
        bm_ranks = _ranks(self._bm25.score_map(query), self._depth)
        dn_ranks = _ranks(self._dense.score_map(query), self._depth)
        fused: dict[str, float] = {}
        for doc_id, rank in bm_ranks.items():
            fused[doc_id] = fused.get(doc_id, 0.0) + (1.0 - self._alpha) / (self._c + rank)
        for doc_id, rank in dn_ranks.items():
            fused[doc_id] = fused.get(doc_id, 0.0) + self._alpha / (self._c + rank)
        return fused

    def search(self, query: str, top_k: int) -> list[ScoredDoc]:
        fused = self.score_map(query)
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        return [ScoredDoc(doc_id, score) for doc_id, score in ranked[:top_k]]
