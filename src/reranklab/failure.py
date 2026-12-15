"""Failure analysis: where reranking helped, where it hurt, and how often it broke a good top-1.

Given one (retriever, k) configuration's per-query records, we rank queries by the change in nDCG@10
from stage-1 to reranked, and surface the worst regressions and the biggest fixes with the relevant
doc ids and a one-line reason. We also count the queries stage-1 already had right at rank 1 that
reranking then got wrong, because that is the failure mode that most erodes trust in a reranker.
"""

from __future__ import annotations

from dataclasses import dataclass

from reranklab.eval import PerQuery


def _first_relevant_rank(ranked: list[str], relevant: set[str]) -> int | None:
    for i, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return i
    return None


@dataclass(frozen=True, slots=True)
class QueryCase:
    query_id: str
    relevant: list[str]
    stage1_rank: int | None
    rerank_rank: int | None
    delta_ndcg10: float
    reason: str


@dataclass(frozen=True, slots=True)
class FailureReport:
    retriever: str
    k: int
    hurt: list[QueryCase]
    fixed: list[QueryCase]
    top1_kept_by_stage1: int
    top1_broken_by_rerank: int

    @property
    def top1_break_rate(self) -> float:
        return self.top1_broken_by_rerank / self.top1_kept_by_stage1 if self.top1_kept_by_stage1 else 0.0


def _case(pq: PerQuery, relevant: set[str]) -> QueryCase:
    s_rank = _first_relevant_rank(pq.stage1_ranked, relevant)
    r_rank = _first_relevant_rank(pq.rerank_ranked, relevant)
    delta = pq.rerank_ndcg10 - pq.stage1_ndcg10
    if delta < 0:
        reason = f"cross-encoder moved the first relevant doc from rank {s_rank} to {r_rank}"
    elif delta > 0:
        reason = f"cross-encoder lifted the first relevant doc from rank {s_rank} to {r_rank}"
    else:
        reason = "no change to the first relevant doc's rank"
    return QueryCase(
        query_id=pq.query_id,
        relevant=sorted(relevant),
        stage1_rank=s_rank,
        rerank_rank=r_rank,
        delta_ndcg10=delta,
        reason=reason,
    )


def analyse(
    per_query: list[PerQuery],
    qrels: dict[str, set[str]],
    retriever: str,
    k: int,
    *,
    n: int = 5,
) -> FailureReport:
    cases = [_case(pq, qrels.get(pq.query_id, set())) for pq in per_query]
    hurt = sorted((c for c in cases if c.delta_ndcg10 < 0), key=lambda c: c.delta_ndcg10)[:n]
    fixed = sorted(
        (c for c in cases if c.delta_ndcg10 > 0), key=lambda c: -c.delta_ndcg10
    )[:n]
    kept = [c for c in cases if c.stage1_rank == 1]
    broken = sum(1 for c in kept if c.rerank_rank != 1)
    return FailureReport(
        retriever=retriever,
        k=k,
        hurt=hurt,
        fixed=fixed,
        top1_kept_by_stage1=len(kept),
        top1_broken_by_rerank=broken,
    )
