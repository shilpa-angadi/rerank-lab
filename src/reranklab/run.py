"""Orchestration: build the indexes once, tune alpha on dev, evaluate on test, bench latency.

This is the single place that wires the pieces together so the CLI and the benchmark script share
exactly one code path. The cross-encoder score for a (query, document) pair is deterministic, so it is
cached and reused across the three retrievers' overlapping candidate pools; this changes nothing about
the numbers, only the wall-clock of a full run. Latency, by contrast, is measured with the uncached
encoder so the reported milliseconds are real per-query inference cost.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from reranklab.bench import Latency, bench_stage1, bench_stage2, describe_machine
from reranklab.bm25 import BM25Index
from reranklab.data import Dataset
from reranklab.dense import DenseIndex
from reranklab.eval import K_SWEEP, POOL_DEPTH, RetrieverResult, evaluate_retriever
from reranklab.failure import FailureReport, analyse
from reranklab.hybrid import HybridRetriever
from reranklab.rerank import MODEL_NAME, CrossEncoderReranker
from reranklab.tune import AlphaSweep, select_alpha
from reranklab.types import Query, ScoredDoc


class CachedScorer:
    """Wrap a reranker so identical (query, document-text) pairs are scored once."""

    def __init__(self, reranker: CrossEncoderReranker) -> None:
        self._reranker = reranker
        self._cache: dict[tuple[str, str], float] = {}

    def __call__(self, query: str, contents: list[str]) -> list[float]:
        out: list[float | None] = [None] * len(contents)
        missing: list[str] = []
        missing_idx: list[int] = []
        for i, c in enumerate(contents):
            cached = self._cache.get((query, c))
            if cached is None:
                missing.append(c)
                missing_idx.append(i)
            else:
                out[i] = cached
        if missing:
            scored = self._reranker.score(query, missing)
            for j, i in enumerate(missing_idx):
                self._cache[(query, contents[i])] = scored[j]
                out[i] = scored[j]
        return [v for v in out if v is not None]


@dataclass(slots=True)
class RunResult:
    dataset: str
    split: str
    n_queries: int
    n_docs: int
    machine: str
    model: str
    alpha: AlphaSweep
    results: dict[str, RetrieverResult]
    stage1_latency: dict[str, Latency]
    stage2_latency: dict[int, Latency]
    failure: FailureReport
    best_config: tuple[str, int]  # (retriever, k) with the best test nDCG@10


def full_run(
    test: Dataset,
    dev_queries: list[Query],
    dev_qrels: dict[str, set[str]],
    *,
    ks: tuple[int, ...] = K_SWEEP,
    pool_depth: int = POOL_DEPTH,
    bench_queries: int = 50,
) -> RunResult:
    documents = test.documents

    # Tune alpha on dev (train qrels), with its own BM25/dense indexes.
    bm25 = BM25Index(documents)
    dense = DenseIndex(documents)
    sweep = select_alpha(bm25, dense, dev_queries, dev_qrels)

    hybrid = HybridRetriever(bm25, dense, alpha=sweep.best_alpha)
    scorers: dict[str, Callable[[str, int], list[ScoredDoc]]] = {
        "BM25": bm25.search,
        "dense": dense.search,
        "hybrid": hybrid.search,
    }
    doc_map = {d.doc_id: d for d in documents}
    content = lambda did: doc_map[did].content  # noqa: E731

    reranker = CrossEncoderReranker()
    cached = CachedScorer(reranker)

    results: dict[str, RetrieverResult] = {}
    for name, scorer in scorers.items():
        results[name] = evaluate_retriever(
            name, scorer, cached, content, test.queries, test.qrels, ks=ks, pool_depth=pool_depth
        )

    # Best test configuration by nDCG@10 (for the failure analysis and the headline).
    best_name, best_k, best_nd = "", ks[0], -1.0
    for name, res in results.items():
        for k, row in res.reranked.items():
            if row.ndcg10 > best_nd:
                best_name, best_k, best_nd = name, k, row.ndcg10
    failure = analyse(results[best_name].per_query[best_k], test.qrels, best_name, best_k)

    # Latency: stage-1 per retriever, stage-2 per k (uncached encoder), on a sample of queries.
    sample = test.queries[:bench_queries]
    reranker.score("warm up the model", ["a short warm-up document so timing excludes the load"])
    stage1_latency = {
        name: bench_stage1(scorer, sample, pool_depth=pool_depth) for name, scorer in scorers.items()
    }
    stage2_latency = {
        k: bench_stage2(reranker.score, scorers["hybrid"], content, sample, k=k, pool_depth=pool_depth)
        for k in ks
    }

    return RunResult(
        dataset=test.name,
        split="test",
        n_queries=len([q for q in test.queries if test.qrels.get(q.query_id)]),
        n_docs=len(documents),
        machine=describe_machine(),
        model=MODEL_NAME,
        alpha=sweep,
        results=results,
        stage1_latency=stage1_latency,
        stage2_latency=stage2_latency,
        failure=failure,
        best_config=(best_name, best_k),
    )
