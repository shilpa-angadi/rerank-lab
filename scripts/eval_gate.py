"""Tiny-fixture eval gate for CI: run the whole pipeline on ``tests/fixtures/tiny`` and check invariants.

This exercises the real path end to end (tune alpha on dev, retrieve, cross-encoder rerank, latency,
write results) on a handful of offline documents, so a break anywhere in the pipeline fails CI without
needing the full SciFact download. It asserts only things that must hold by construction, not tuned
numbers: every metric is a probability in [0, 1], and Recall@100 is exactly 1.0 because all gold docs
live in an 8-document corpus, so a top-100 pool always contains them.
"""

from __future__ import annotations

import sys
from pathlib import Path

from reranklab.data import load_dataset
from reranklab.run import full_run

FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "tiny"


def main() -> int:
    test = load_dataset(FIXTURE, "test")
    dev = load_dataset(FIXTURE, "train")
    run = full_run(test, dev.queries, dev.qrels, ks=(2, 5), bench_queries=4)

    failures: list[str] = []
    for name, res in run.results.items():
        rows = [res.stage1, *res.reranked.values()]
        for row in rows:
            for field in ("ndcg10", "recall100", "mrr10", "top1"):
                v = getattr(row, field)
                if not 0.0 <= v <= 1.0:
                    failures.append(f"{name}.{field}={v} out of [0,1]")
        if abs(res.stage1.recall100 - 1.0) > 1e-9:
            failures.append(f"{name} Recall@100={res.stage1.recall100}, expected 1.0 on the 8-doc fixture")
        for k, row in res.reranked.items():
            if abs(row.recall100 - res.stage1.recall100) > 1e-9:
                failures.append(f"{name} rerank k={k} changed Recall@100 (must only reorder the pool)")

    if failures:
        print("EVAL GATE FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"EVAL GATE PASSED: {len(run.results)} retrievers, alpha={run.alpha.best_alpha}, "
          f"best config {run.best_config[0]}+k={run.best_config[1]}, Recall@100=1.0 as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
