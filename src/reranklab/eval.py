"""The evaluation: stage-1 retrieval, then cross-encoder reranking over a k-sweep, scored on test.

For each stage-1 retriever (BM25, dense, hybrid) we retrieve a pool of ``POOL_DEPTH`` candidates per
query, score stage-1 as-is, then rerank the top ``k`` for every ``k`` in the sweep. The cross-encoder
scores each (query, document) pair independently, so the pool is scored once per query and every ``k``
reorders a prefix of those cached scores: scoring 100 pairs then reading the top 10 is identical to
scoring only the top 10. Latency is measured separately in ``bench.py`` where each ``k`` is timed on
its own. Recall@100 is reported once per retriever: reranking only reorders within the pool, so it
cannot change which documents are in the top 100 (the ceiling reranking works under).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from reranklab.metrics import ndcg_at_k, recall_at_k, reciprocal_rank_at_k, top1
from reranklab.types import Query, ScoredDoc

POOL_DEPTH = 100
K_SWEEP = (10, 20, 50, 100)

Scorer = Callable[[str, int], list[ScoredDoc]]  # (query, top_k) -> ranked docs


@dataclass(frozen=True, slots=True)
class MetricRow:
    ndcg10: float
    recall100: float
    mrr10: float
    top1: float


@dataclass(slots=True)
class PerQuery:
    """One query's outcome under a (retriever, k) config, kept for failure analysis."""

    query_id: str
    stage1_ranked: list[str]
    rerank_ranked: list[str]
    stage1_ndcg10: float
    rerank_ndcg10: float


@dataclass(slots=True)
class RetrieverResult:
    name: str
    stage1: MetricRow
    reranked: dict[int, MetricRow] = field(default_factory=dict)
    per_query: dict[int, list[PerQuery]] = field(default_factory=dict)


def _aggregate(rankings: list[tuple[list[str], set[str]]]) -> MetricRow:
    n = len(rankings)
    if n == 0:
        return MetricRow(0.0, 0.0, 0.0, 0.0)
    nd = sum(ndcg_at_k(r, rel, 10) for r, rel in rankings) / n
    rc = sum(recall_at_k(r, rel, 100) for r, rel in rankings) / n
    mrr = sum(reciprocal_rank_at_k(r, rel, 10) for r, rel in rankings) / n
    t1 = sum(top1(r, rel) for r, rel in rankings) / n
    return MetricRow(ndcg10=nd, recall100=rc, mrr10=mrr, top1=t1)


def evaluate_retriever(
    name: str,
    scorer: Scorer,
    rerank_scores: Callable[[str, list[str]], list[float]],
    content: Callable[[str], str],
    queries: list[Query],
    qrels: dict[str, set[str]],
    *,
    ks: tuple[int, ...] = K_SWEEP,
    pool_depth: int = POOL_DEPTH,
) -> RetrieverResult:
    """Evaluate one stage-1 retriever and its reranked variants across the k-sweep."""
    stage1_rankings: list[tuple[list[str], set[str]]] = []
    reranked_rankings: dict[int, list[tuple[list[str], set[str]]]] = {k: [] for k in ks}
    per_query: dict[int, list[PerQuery]] = {k: [] for k in ks}

    for q in queries:
        relevant = qrels.get(q.query_id, set())
        if not relevant:
            continue
        pool = scorer(q.text, pool_depth)
        pool_ids = [sd.doc_id for sd in pool]
        stage1_rankings.append((pool_ids, relevant))
        stage1_nd = ndcg_at_k(pool_ids, relevant, 10)

        # Score the whole pool once with the cross-encoder; reuse per k.
        pool_scores = rerank_scores(q.text, [content(did) for did in pool_ids]) if pool_ids else []

        for k in ks:
            head = pool_ids[:k]
            head_scored = sorted(
                zip(head, pool_scores[:k], strict=True), key=lambda ds: (-ds[1], ds[0])
            )
            reranked_ids = [d for d, _ in head_scored] + pool_ids[k:]
            reranked_rankings[k].append((reranked_ids, relevant))
            per_query[k].append(
                PerQuery(
                    query_id=q.query_id,
                    stage1_ranked=pool_ids,
                    rerank_ranked=reranked_ids,
                    stage1_ndcg10=stage1_nd,
                    rerank_ndcg10=ndcg_at_k(reranked_ids, relevant, 10),
                )
            )

    return RetrieverResult(
        name=name,
        stage1=_aggregate(stage1_rankings),
        reranked={k: _aggregate(reranked_rankings[k]) for k in ks},
        per_query=per_query,
    )
