"""Run the full SciFact benchmark: tune, evaluate, bench latency, write results and the chart.

This is the manual, heavy run (hundreds of test queries, the real cross-encoder). CI does not run it;
CI runs the tiny-fixture gate in ``tests/``. Usage::

    uv run python scripts/run_benchmark.py                 # SciFact (downloads on first run)
    uv run python scripts/run_benchmark.py --data path     # a BEIR dataset dir you already have
"""

from __future__ import annotations

import argparse
from pathlib import Path

from reranklab.charts import Curve, CurvePoint, render
from reranklab.data import download_scifact, load_dataset
from reranklab.report import results_table, write_results
from reranklab.run import full_run


def build_curves(run) -> list[Curve]:  # type: ignore[no-untyped-def]
    curves: list[Curve] = []
    for name, res in run.results.items():
        points = [CurvePoint(k=0, added_latency_ms=0.0, ndcg10=res.stage1.ndcg10)]
        for k in sorted(res.reranked):
            points.append(
                CurvePoint(
                    k=k,
                    added_latency_ms=run.stage2_latency[k].p50_ms,
                    ndcg10=res.reranked[k].ndcg10,
                )
            )
        curves.append(Curve(retriever=name, points=points))
    return curves


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the full rerank-lab benchmark.")
    ap.add_argument("--data", default=None, help="BEIR dataset dir. Defaults to SciFact (downloaded).")
    ap.add_argument("--split", default="test")
    ap.add_argument("--dev-split", default="train")
    ap.add_argument("--bench-queries", type=int, default=50)
    ap.add_argument("--out", default="evals")
    ap.add_argument("--chart", default="assets/quality_latency.png")
    args = ap.parse_args()

    root = Path(args.data) if args.data else download_scifact("data")
    print(f"Loading {root} ...")
    test = load_dataset(root, args.split)
    dev = load_dataset(root, args.dev_split)
    print(f"{len(test.documents)} docs, {len(test.queries)} {args.split} queries, {len(dev.queries)} dev queries")

    run = full_run(test, dev.queries, dev.qrels, bench_queries=args.bench_queries)

    # Persist the computed result immediately: the compute is the expensive part, so a bug in
    # rendering or writing must never force a recompute.
    import pickle

    pkl = Path("data") / "last_run.pkl"
    pkl.parent.mkdir(parents=True, exist_ok=True)
    pkl.write_bytes(pickle.dumps(run))
    print(f"(saved raw result to {pkl})")

    # Print the table before writing files, so numbers reach stdout even if a write fails.
    print("\n" + results_table(run))

    md, js = write_results(run, test, args.out)
    chart = render(build_curves(run), args.chart, title="SciFact: nDCG@10 vs added rerank latency")

    print(f"\nalpha (dense weight), tuned on dev: {run.alpha.best_alpha}")
    print(f"dev alpha grid: {run.alpha.grid}")
    print(f"best test config: {run.best_config[0]} + rerank k={run.best_config[1]}")
    print(f"\nwrote {md}, {js}, {chart}")


if __name__ == "__main__":
    main()
