# rerank-lab

[![CI](https://github.com/shilpa-angadi/rerank-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shilpa-angadi/rerank-lab/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Does a cross-encoder reranker actually improve retrieval on a real benchmark, and what does it cost in
latency? This measures it on **SciFact** (BEIR), end to end, keyless, on a laptop CPU. Every number
below comes from a run that was actually executed; nothing is estimated or rounded up.

## The headline

On SciFact's 300 test queries, reranking the top candidates with
`Xenova/ms-marco-MiniLM-L-6-v2` (a MiniLM cross-encoder, ONNX, no torch):

- **BM25 is already strong, so reranking it buys little for a lot:** nDCG@10 goes **0.6625 → 0.6819**
  (+0.019, about 3% relative) at the best depth k=20, but that rerank **adds ~500 ms per query** on top
  of ~1 ms retrieval. Deeper (k=100) costs 2.3 s per query for slightly *less* nDCG.
- **Where it earns its keep is a weak first stage:** static-embedding dense retrieval goes
  **0.5064 → 0.6712** (+0.165) once reranked. A cross-encoder mostly rescues bad candidate ordering; it
  adds little to ordering that is already good.
- **Reranking is not free of regressions:** at the best config it broke a correct rank-1 result on
  **22 of 164 queries (13.4%)** that BM25 already had right.

The one chart, nDCG@10 against the latency reranking adds:

![nDCG@10 vs added rerank latency on SciFact](assets/quality_latency.png)

## Demo

![rerank-lab pulling the relevant SciFact paper to the top with a cross-encoder](https://raw.githubusercontent.com/shilpa-angadi/rerank-lab/demo-media/demo.gif)

## Results

SciFact test split, 300 queries, 5,183 documents. Hybrid is weighted RRF of BM25 and dense; its weight
(the dense weight `alpha`) was tuned on the train split and came out **0.0**, so hybrid reduces to BM25
here (see "What didn't work"). Recall@100 is the ceiling reranking works under: it reorders the pool, so
it cannot change which documents are in the top 100.

| retriever | config | nDCG@10 | Recall@100 | MRR@10 | top-1 |
|---|---|--:|--:|--:|--:|
| BM25 | stage-1 only | 0.6625 | 0.8759 | 0.6310 | 0.5467 |
| BM25 | + rerank k=10 | 0.6677 | 0.8759 | 0.6457 | 0.5700 |
| BM25 | + rerank k=20 | **0.6819** | 0.8759 | 0.6533 | 0.5733 |
| BM25 | + rerank k=50 | 0.6817 | 0.8759 | 0.6554 | 0.5767 |
| BM25 | + rerank k=100 | 0.6798 | 0.8759 | 0.6523 | 0.5733 |
| dense | stage-1 only | 0.5064 | 0.8590 | 0.4666 | 0.3767 |
| dense | + rerank k=10 | 0.5816 | 0.8590 | 0.5659 | 0.5067 |
| dense | + rerank k=20 | 0.6159 | 0.8590 | 0.5946 | 0.5333 |
| dense | + rerank k=50 | 0.6562 | 0.8590 | 0.6309 | 0.5667 |
| dense | + rerank k=100 | 0.6712 | 0.8590 | 0.6419 | 0.5700 |
| hybrid | stage-1 only | 0.6625 | 0.8759 | 0.6310 | 0.5467 |
| hybrid | + rerank k=20 | 0.6819 | 0.8759 | 0.6533 | 0.5733 |

BM25 nDCG@10 of 0.6625 matches BEIR's published SciFact BM25 (0.665), which is the check that the first
stage is implemented correctly.

### Latency

Measured on 50 queries, stage-1 and stage-2 timed separately. Machine:
**Apple M3 Pro, macOS 14.4.1 (arm64), Python 3.12, CPU only**.

| stage | config | p50 (ms) | p95 (ms) | mean (ms) |
|---|---|--:|--:|--:|
| stage-1 | BM25 retrieve top-100 | 1.09 | 2.41 | 1.13 |
| stage-1 | dense retrieve top-100 | 0.36 | 0.37 | 0.36 |
| stage-1 | hybrid retrieve top-100 | 2.87 | 4.10 | 2.86 |
| stage-2 | rerank k=10 | 260.96 | 323.57 | 260.85 |
| stage-2 | rerank k=20 | 502.38 | 622.97 | 502.48 |
| stage-2 | rerank k=50 | 1184.10 | 1487.67 | 1206.12 |
| stage-2 | rerank k=100 | 2313.20 | 2858.93 | 2383.70 |

Reranking is **two to three orders of magnitude** slower than the retrieval it sits on top of, and the
cost is roughly linear in k. That is the whole tradeoff this repo exists to make visible.

## Failure analysis

Best test config, **BM25 + rerank k=20**. Reranking broke a correct rank-1 result on **22 of 164**
queries that stage-1 already had right (13.4%). It also rescued many that stage-1 had buried. Five of
each, with the relevant doc id and what moved, are in [`evals/results.md`](evals/results.md). Examples:

- **Fixed:** query 575 (domesticated *Saccharomyces cerevisiae*). The relevant paper went from rank 16
  to rank 1.
- **Hurt:** query 660 (ivermectin for onchocerciasis). The relevant paper went from rank 1 to rank 12,
  because a broader "neglected tropical diseases policy" paper reads as more on-topic to the
  cross-encoder than the specific drug-disease pairing the query actually needs.

## Reproduce

No keys, no accounts. SciFact and the cross-encoder download on first run.

```bash
uv sync
# the full benchmark: downloads SciFact + the model, scores all 300 test queries, writes
# evals/results.{md,json} and assets/quality_latency.png (about 25 minutes on a laptop CPU)
uv run python scripts/run_benchmark.py

# a single query, stage-1 then reranked, to see the reordering:
uv run rerank-lab query "domesticated yeast used in brewing" --retriever bm25 --no-rerank
uv run rerank-lab query "domesticated yeast used in brewing" --retriever bm25 --rerank --k 20

# latency only:
uv run rerank-lab bench
```

The committed numbers come from a local run on the machine named above, not from CI. CI runs lint, the
offline unit tests, and a tiny-fixture eval gate; the full benchmark is a manual workflow.

## What didn't work

- **Static-embedding dense retrieval is weak on SciFact, and hybrid could not fix it.** The RRF weight
  was tuned on the train split over `alpha` in 0.0 to 1.0; dev nDCG@10 fell monotonically as dense got
  more weight (0.668 at alpha=0.0 down to 0.520 at alpha=1.0). So the tuner set the dense weight to
  **zero** and hybrid became BM25. I kept hybrid in the results rather than hide the null finding: on
  this dataset, fusing a weak dense signal into a strong lexical one only hurt. A contextual dense
  encoder (a real sentence transformer) would likely change this, and is deliberately out of scope here
  (no torch, keyless).
- **Deeper reranking is not better.** BM25 + rerank peaks at k=20 (0.6819) and then *drops* slightly at
  k=50 and k=100, while latency keeps climbing. Feeding the cross-encoder more weak-tail candidates gives
  it more chances to promote a plausible-but-wrong document.
- **The cross-encoder has a topicality bias.** Several regressions (e.g. query 660) are cases where a
  broad, highly on-topic document outranks the narrow one the query actually needs.

## Defend the choices

- **Why this cross-encoder.** `ms-marco-MiniLM-L-6-v2` is the conventional small MS MARCO cross-encoder:
  strong for its size, runs on CPU, and ships as ONNX through fastembed with no torch dependency, which
  keeps the repo keyless and installable anywhere. A larger reranker would raise both nDCG and latency;
  the point here is to measure the tradeoff with the standard small model, not to win a leaderboard.
- **Why these k values (10, 20, 50, 100).** They span the useful range: 10 is a typical production rerank
  depth, 100 is where Recall@100 caps the achievable gain. The sweep shows the curve flattening (and
  turning down for BM25) well before 100, which is the finding.
- **Why tune the weight on a dev split.** The hybrid weight is the only fitted quantity in the lab.
  Fitting it on the test queries would be training on the test set, so it is chosen on the train split
  and frozen. That it chose 0.0 is itself the honest result.
- **Why SciFact.** It is a real BEIR dataset small enough (5,183 docs, 300 test queries) to run fully on
  a laptop and in reasonable time, with binary relevance that these metrics handle directly.

## Limits

- **One dataset, English, scientific claims.** SciFact is narrow; these numbers do not transfer
  unchanged to web search, code search or other domains.
- **A small static dense encoder.** model2vec `potion-base-8M` is fast and keyless but weak; a real
  sentence transformer would make the dense and hybrid stages stronger and might change the hybrid
  verdict.
- **A small reranker, CPU latency only.** The latency numbers are for one 6-layer MiniLM on an Apple M3
  Pro. A GPU, a different CPU, or a larger model would all move them. They are a shape, not a promise.
- **Not production.** This is a measurement lab, not a serving system: no batching across queries, no
  caching layer, no ANN index (SciFact is small enough for exact search).

## Data and licence

SciFact (Wadden et al., 2020), distributed via BEIR (Thakur et al., 2021). The dataset is released under
**CC BY-NC 2.0** (non-commercial); it is downloaded on demand and never committed to this repo. The code
in this repository is MIT licensed.
