"""Pick the hybrid RRF weight ``alpha`` on a dev split, never on the test queries.

The weight that fuses BM25 and dense is the one fitted quantity in the whole lab. Fitting it on the
same queries used to report results would be training on the test set. So ``select_alpha`` sweeps a
small grid and picks the value with the best mean nDCG@10 on a *dev* set of queries (SciFact's train
qrels), and that value is then frozen for the test run.
"""

from __future__ import annotations

from dataclasses import dataclass

from reranklab.bm25 import BM25Index
from reranklab.dense import DenseIndex
from reranklab.hybrid import HybridRetriever
from reranklab.metrics import ndcg_at_k
from reranklab.types import Query

ALPHA_GRID = [round(0.1 * i, 1) for i in range(11)]  # 0.0 .. 1.0


@dataclass(frozen=True, slots=True)
class AlphaSweep:
    """The result of the dev sweep: the chosen alpha and the full grid for the write-up."""

    best_alpha: float
    grid: list[tuple[float, float]]  # (alpha, mean nDCG@10 on dev)


def select_alpha(
    bm25: BM25Index,
    dense: DenseIndex,
    dev_queries: list[Query],
    dev_qrels: dict[str, set[str]],
    *,
    grid: list[float] = ALPHA_GRID,
    k: int = 10,
) -> AlphaSweep:
    results: list[tuple[float, float]] = []
    for alpha in grid:
        retriever = HybridRetriever(bm25, dense, alpha=alpha)
        scores = []
        for q in dev_queries:
            relevant = dev_qrels.get(q.query_id, set())
            if not relevant:
                continue
            ranked = [sd.doc_id for sd in retriever.search(q.text, k)]
            scores.append(ndcg_at_k(ranked, relevant, k))
        mean = sum(scores) / len(scores) if scores else 0.0
        results.append((alpha, mean))
    best_alpha = max(results, key=lambda ag: (ag[1], -ag[0]))[0]
    return AlphaSweep(best_alpha=best_alpha, grid=results)
