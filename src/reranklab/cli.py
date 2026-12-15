"""The ``rerank-lab`` command line: ``eval``, ``query`` and ``bench``.

``eval`` runs the whole lab (tune alpha on dev, score the test split, bench latency) and writes
``evals/results.md`` and ``evals/results.json``. ``query`` runs a single query through one retriever
with or without reranking. ``bench`` reports stage-1 and stage-2 latency only.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from reranklab.bm25 import BM25Index
from reranklab.data import download_scifact, load_dataset
from reranklab.dense import DenseIndex
from reranklab.hybrid import HybridRetriever
from reranklab.rerank import CrossEncoderReranker

app = typer.Typer(
    add_completion=False,
    help="Does a cross-encoder reranker improve SciFact retrieval, and at what latency cost?",
)


def _resolve_data(data: str | None, download: bool) -> Path:
    if data:
        return Path(data)
    if download:
        return download_scifact("data")
    return Path("data/scifact")


def _load_alpha(out_dir: str, fallback: float = 0.5) -> float:
    js = Path(out_dir) / "results.json"
    if js.exists():
        try:
            return float(json.loads(js.read_text())["alpha"]["best_alpha"])
        except (KeyError, ValueError):
            return fallback
    return fallback


@app.command()
def eval(
    split: str = typer.Option("test", help="Split to score."),
    dev_split: str = typer.Option("train", help="Split used only to tune the hybrid weight."),
    data: str | None = typer.Option(None, help="Path to a BEIR dataset dir. Defaults to SciFact."),
    download: bool = typer.Option(True, help="Download SciFact if the data dir is missing."),
    out: str = typer.Option("evals", help="Where to write results.md and results.json."),
    bench_queries: int = typer.Option(50, help="Query sample size for latency measurement."),
) -> None:
    from reranklab.report import results_table, write_results
    from reranklab.run import full_run

    root = _resolve_data(data, download)
    typer.echo(f"Loading {root} ({split} split; dev={dev_split}) ...")
    test = load_dataset(root, split)
    dev = load_dataset(root, dev_split)
    typer.echo(
        f"{len(test.documents)} docs, {test.name}: {len(test.queries)} {split} queries, "
        f"{len(dev.queries)} dev queries"
    )
    run = full_run(test, dev.queries, dev.qrels, bench_queries=bench_queries)
    md, js = write_results(run, test, out)
    typer.echo("")
    typer.echo(results_table(run))
    typer.echo("")
    typer.echo(f"alpha (dense weight), tuned on dev: {run.alpha.best_alpha}")
    typer.echo(f"best test config: {run.best_config[0]} + rerank k={run.best_config[1]}")
    typer.echo(f"wrote {md} and {js}")


@app.command()
def query(
    text: str = typer.Argument(..., help="The query text."),
    retriever: str = typer.Option("hybrid", help="bm25 | dense | hybrid"),
    rerank: bool = typer.Option(False, "--rerank/--no-rerank", help="Apply the cross-encoder."),
    k: int = typer.Option(50, help="Rerank depth (candidates reordered)."),
    top: int = typer.Option(10, help="How many results to print."),
    data: str | None = typer.Option(None, help="Path to a BEIR dataset dir. Defaults to SciFact."),
    download: bool = typer.Option(True, help="Download SciFact if the data dir is missing."),
    out: str = typer.Option("evals", help="Where to read the tuned alpha from."),
) -> None:
    root = _resolve_data(data, download)
    docs = load_dataset(root, "test").documents
    doc_map = {d.doc_id: d for d in docs}
    bm25 = BM25Index(docs)
    dense = DenseIndex(docs)
    if retriever == "bm25":
        scorer = bm25.search
    elif retriever == "dense":
        scorer = dense.search
    elif retriever == "hybrid":
        scorer = HybridRetriever(bm25, dense, alpha=_load_alpha(out)).search
    else:
        raise typer.BadParameter("retriever must be bm25, dense or hybrid")

    pool = scorer(text, max(k, top))
    if rerank:
        reranker = CrossEncoderReranker()
        pool = reranker.rerank(text, pool, lambda did: doc_map[did].content, k)
    typer.echo(f"query: {text}")
    typer.echo(f"retriever: {retriever}{' + rerank k=' + str(k) if rerank else ''}")
    for i, sd in enumerate(pool[:top], start=1):
        d = doc_map[sd.doc_id]
        typer.echo(f"{i:>2}. [{sd.score:+.3f}] {sd.doc_id}  {d.title[:90]}")


@app.command()
def bench(
    data: str | None = typer.Option(None, help="Path to a BEIR dataset dir. Defaults to SciFact."),
    download: bool = typer.Option(True, help="Download SciFact if the data dir is missing."),
    queries: int = typer.Option(50, help="Query sample size."),
) -> None:
    from reranklab.bench import bench_stage1, bench_stage2, describe_machine
    from reranklab.eval import K_SWEEP, POOL_DEPTH

    root = _resolve_data(data, download)
    ds = load_dataset(root, "test")
    doc_map = {d.doc_id: d for d in ds.documents}
    bm25 = BM25Index(ds.documents)
    dense = DenseIndex(ds.documents)
    hybrid = HybridRetriever(bm25, dense, alpha=_load_alpha("evals"))
    reranker = CrossEncoderReranker()
    reranker.score("warm up", ["a short warm-up document"])
    sample = ds.queries[:queries]
    typer.echo(f"Machine: {describe_machine()}")
    typer.echo(f"Measured on {len(sample)} queries.\n")
    typer.echo("stage-1 retrieval latency (per query):")
    for name, scorer in (("BM25", bm25.search), ("dense", dense.search), ("hybrid", hybrid.search)):
        lat = bench_stage1(scorer, sample, pool_depth=POOL_DEPTH)
        typer.echo(f"  {name:<7} p50 {lat.p50_ms:7.2f} ms  p95 {lat.p95_ms:7.2f} ms  mean {lat.mean_ms:7.2f} ms")
    typer.echo("\nstage-2 rerank latency (per query):")
    content = lambda did: doc_map[did].content  # noqa: E731
    for kk in K_SWEEP:
        lat = bench_stage2(reranker.score, hybrid.search, content, sample, k=kk, pool_depth=POOL_DEPTH)
        typer.echo(f"  k={kk:<4} p50 {lat.p50_ms:7.2f} ms  p95 {lat.p95_ms:7.2f} ms  mean {lat.mean_ms:7.2f} ms")
