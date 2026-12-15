"""Latency measurement, stage-1 and stage-2 timed separately on the same machine.

Stage-1 latency is the time to retrieve the candidate pool for a query. Stage-2 latency is the time
the cross-encoder takes to score the top ``k`` candidates for a query, timed once per ``k`` so the
cost of a deeper rerank is visible. We report p50, p95 and mean per query in milliseconds. The
machine is recorded alongside the numbers because CPU latency is only meaningful with the CPU named.
"""

from __future__ import annotations

import math
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass

from reranklab.types import Query, ScoredDoc

Scorer = Callable[[str, int], list[ScoredDoc]]


@dataclass(frozen=True, slots=True)
class Latency:
    p50_ms: float
    p95_ms: float
    mean_ms: float
    n: int


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile in milliseconds; ``values`` need not be sorted."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[rank - 1] * 1000.0


def _summarise(seconds: list[float]) -> Latency:
    if not seconds:
        return Latency(0.0, 0.0, 0.0, 0)
    mean_ms = sum(seconds) / len(seconds) * 1000.0
    return Latency(
        p50_ms=_percentile(seconds, 50),
        p95_ms=_percentile(seconds, 95),
        mean_ms=mean_ms,
        n=len(seconds),
    )


def describe_machine() -> str:
    return (
        f"{platform.platform()} | {platform.processor() or platform.machine()} | "
        f"Python {platform.python_version()}"
    )


def bench_stage1(scorer: Scorer, queries: list[Query], *, pool_depth: int, repeats: int = 1) -> Latency:
    times: list[float] = []
    for q in queries:
        for _ in range(repeats):
            t0 = time.perf_counter()
            scorer(q.text, pool_depth)
            times.append(time.perf_counter() - t0)
    return _summarise(times)


def bench_stage2(
    rerank_scores: Callable[[str, list[str]], list[float]],
    scorer: Scorer,
    content: Callable[[str], str],
    queries: list[Query],
    *,
    k: int,
    pool_depth: int,
) -> Latency:
    """Time the cross-encoder scoring the top ``k`` candidates per query (stage-1 time excluded)."""
    times: list[float] = []
    for q in queries:
        pool = scorer(q.text, pool_depth)
        docs = [content(sd.doc_id) for sd in pool[:k]]
        t0 = time.perf_counter()
        rerank_scores(q.text, docs)
        times.append(time.perf_counter() - t0)
    return _summarise(times)
