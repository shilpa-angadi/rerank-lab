"""Retrieval metrics, computed locally with no model and no network so CI can gate on them.

Binary relevance: SciFact qrels label a (query, document) pair relevant or not. ``relevant`` is the
set of relevant doc ids for a query; ``ranked`` is the retriever's output, best first. Every metric
here is checked against a hand-computed value in ``tests/test_metrics.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant documents that appear in the top ``k``."""
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / len(relevant)


def reciprocal_rank_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant result within the top ``k``, else 0 (this is MRR per query)."""
    for i, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def top1(ranked: Sequence[str], relevant: set[str]) -> float:
    """1.0 if the rank-1 result is relevant, else 0.0 (hit@1 / precision@1)."""
    if not ranked:
        return 0.0
    return 1.0 if ranked[0] in relevant else 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Normalised discounted cumulative gain at ``k`` for binary relevance."""
    dcg = 0.0
    for i, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg
