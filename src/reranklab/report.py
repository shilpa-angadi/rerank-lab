"""Render a RunResult to the console, to ``evals/results.md`` and to ``evals/results.json``.

Displayed numbers are shown to four decimals; the JSON keeps full float precision. Nothing is rounded
up: these are the literal means over the test queries from the run that produced the file.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from reranklab.data import Dataset
from reranklab.run import RunResult


def _f(x: float) -> str:
    return f"{x:.4f}"


def results_table(run: RunResult) -> str:
    lines = [
        "| retriever | config | nDCG@10 | Recall@100 | MRR@10 | top-1 |",
        "|---|---|--:|--:|--:|--:|",
    ]
    for name, res in run.results.items():
        lines.append(
            f"| {name} | stage-1 only | {_f(res.stage1.ndcg10)} | {_f(res.stage1.recall100)} "
            f"| {_f(res.stage1.mrr10)} | {_f(res.stage1.top1)} |"
        )
        for k in sorted(res.reranked):
            row = res.reranked[k]
            lines.append(
                f"| {name} | + rerank k={k} | {_f(row.ndcg10)} | {_f(row.recall100)} "
                f"| {_f(row.mrr10)} | {_f(row.top1)} |"
            )
    return "\n".join(lines)


def latency_table(run: RunResult) -> str:
    n_bench = next(iter(run.stage1_latency.values())).n if run.stage1_latency else 0
    lines = [
        f"Measured on {n_bench} queries. Machine: {run.machine}.",
        "",
        "| stage | config | p50 (ms) | p95 (ms) | mean (ms) |",
        "|---|---|--:|--:|--:|",
    ]
    for name, lat in run.stage1_latency.items():
        lines.append(
            f"| stage-1 | {name} retrieve top-100 | {_f_ms(lat.p50_ms)} | "
            f"{_f_ms(lat.p95_ms)} | {_f_ms(lat.mean_ms)} |"
        )
    for k in sorted(run.stage2_latency):
        lat = run.stage2_latency[k]
        lines.append(f"| stage-2 | rerank k={k} | {_f_ms(lat.p50_ms)} | {_f_ms(lat.p95_ms)} | {_f_ms(lat.mean_ms)} |")
    return "\n".join(lines)


def _f_ms(x: float) -> str:
    return f"{x:.2f}"


def quality_latency_table(run: RunResult) -> str:
    lines = [
        "| retriever | k | nDCG@10 | added rerank latency p50 (ms) | p95 (ms) |",
        "|---|--:|--:|--:|--:|",
    ]
    for name, res in run.results.items():
        for k in sorted(res.reranked):
            lat = run.stage2_latency[k]
            lines.append(
                f"| {name} | {k} | {_f(res.reranked[k].ndcg10)} | {_f_ms(lat.p50_ms)} | {_f_ms(lat.p95_ms)} |"
            )
    return "\n".join(lines)


def failure_section(run: RunResult, dataset: Dataset) -> str:
    fr = run.failure
    doc_map = dataset.doc_map
    q_text = {q.query_id: q.text for q in dataset.queries}

    def _title(did: str) -> str:
        d = doc_map.get(did)
        return (d.title or d.text[:60]) if d else did

    out = [
        f"Configuration analysed: **{fr.retriever} + rerank k={fr.k}** (the best test nDCG@10).",
        "",
        f"Reranking broke a correct top-1 on **{fr.top1_broken_by_rerank} of {fr.top1_kept_by_stage1}** "
        f"queries that stage-1 already had right at rank 1 "
        f"(**{fr.top1_break_rate * 100:.1f}%**).",
        "",
        "### 5 queries reranking made worse",
        "",
        "| query_id | relevant doc(s) | stage-1 rank | rerank rank | nDCG@10 delta | reason |",
        "|---|---|--:|--:|--:|---|",
    ]
    for c in fr.hurt:
        rel = ", ".join(f"`{d}` ({_title(d)})" for d in c.relevant)
        out.append(
            f"| `{c.query_id}` ({q_text.get(c.query_id, '')[:48]}) | {rel} | {c.stage1_rank} "
            f"| {c.rerank_rank} | {c.delta_ndcg10:+.4f} | {c.reason} |"
        )
    out += [
        "",
        "### 5 queries reranking fixed",
        "",
        "| query_id | relevant doc(s) | stage-1 rank | rerank rank | nDCG@10 delta | reason |",
        "|---|---|--:|--:|--:|---|",
    ]
    for c in fr.fixed:
        rel = ", ".join(f"`{d}` ({_title(d)})" for d in c.relevant)
        out.append(
            f"| `{c.query_id}` ({q_text.get(c.query_id, '')[:48]}) | {rel} | {c.stage1_rank} "
            f"| {c.rerank_rank} | {c.delta_ndcg10:+.4f} | {c.reason} |"
        )
    return "\n".join(out)


def to_json(run: RunResult) -> dict[str, object]:
    return {
        "dataset": run.dataset,
        "split": run.split,
        "n_queries": run.n_queries,
        "n_docs": run.n_docs,
        "machine": run.machine,
        "model": run.model,
        "alpha": {
            "best_alpha": run.alpha.best_alpha,
            "dev_grid": [{"alpha": a, "dev_ndcg10": v} for a, v in run.alpha.grid],
        },
        "best_config": {"retriever": run.best_config[0], "k": run.best_config[1]},
        "results": {
            name: {
                "stage1": asdict(res.stage1),
                "reranked": {str(k): asdict(row) for k, row in res.reranked.items()},
            }
            for name, res in run.results.items()
        },
        "latency_ms": {
            "stage1": {name: asdict(lat) for name, lat in run.stage1_latency.items()},
            "stage2": {str(k): asdict(lat) for k, lat in run.stage2_latency.items()},
        },
        "failure": {
            "retriever": run.failure.retriever,
            "k": run.failure.k,
            "top1_kept_by_stage1": run.failure.top1_kept_by_stage1,
            "top1_broken_by_rerank": run.failure.top1_broken_by_rerank,
            "top1_break_rate": run.failure.top1_break_rate,
        },
    }


def write_results(run: RunResult, dataset: Dataset, out_dir: Path | str = "evals") -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = out / "results.md"
    js = out / "results.json"
    md.write_text(
        f"# rerank-lab results\n\n"
        f"Dataset: **{run.dataset}** ({run.split} split), {run.n_queries} queries, {run.n_docs} docs. "
        f"Reranker: `{run.model}`. Hybrid alpha (dense weight), tuned on dev: **{run.alpha.best_alpha}**.\n\n"
        f"## Retrieval quality\n\n{results_table(run)}\n\n"
        f"## Quality vs latency\n\n{quality_latency_table(run)}\n\n"
        f"## Latency\n\n{latency_table(run)}\n\n"
        f"## Failure analysis\n\n{failure_section(run, dataset)}\n",
        encoding="utf-8",
    )
    js.write_text(json.dumps(to_json(run), indent=2), encoding="utf-8")
    return md, js
