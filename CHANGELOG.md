# Changelog

Newest on top. Format: `date | area | what changed and why`.

2026-12-15 | ci | fix workflows: uv sync + uv run into a project venv (the --system install hit the runner's externally-managed Python) | make CI actually run
2026-12-15 | results+docs | real SciFact run (results.md/json), README with the headline/tables/chart/failure/limits, quality-vs-latency chart, demo tape | publish the measured findings
2026-12-15 | deps | add uv.lock | reproducible installs via uv sync
2026-12-15 | chart | dash the BM25 line so it stays visible when it coincides with hybrid (alpha=0) | honest chart when two retrievers overlap
2026-12-15 | ci | GitHub Actions: lint (ruff+mypy), offline tests, tiny-fixture eval gate; separate manual benchmark workflow | gate every push without the full dataset
2026-12-15 | cli+run | Typer CLI (eval/query/bench), orchestration with cross-encoder score cache, report writer, benchmark + eval-gate scripts | one code path for the CLI and the manual benchmark
2026-12-15 | chart | matplotlib nDCG@10 vs added-rerank-latency curve, one line per retriever, light theme | show the quality/latency tradeoff at a glance
2026-12-15 | bench | per-query stage-1 and stage-2 latency (p50/p95/mean), machine described | report the latency cost of reranking separately from retrieval
2026-12-15 | eval | k-sweep eval (10/20/50/100) scoring the pool once per query + failure analysis + pipeline tests | measure rerank gain honestly, Recall@100 as the ceiling
2026-12-15 | rerank | fastembed cross-encoder (Xenova/ms-marco-MiniLM-L-6-v2, ONNX, no torch) reranking top-k + tests | stage-2 reranking of stage-1 candidates
2026-12-15 | hybrid | weighted RRF fusion (c=60) of BM25 and dense + dev-split alpha sweep + retriever tests | pick the fusion weight on dev, never on the test queries
2026-12-15 | dense | model2vec potion-base-8M static embeddings + exact cosine retrieval | fast keyless dense stage-1, same encoder as rag-eval-lab
2026-12-15 | bm25 | hand-written BM25 Okapi (k1=1.5, b=0.75) with precomputed postings | reproducible, offline stage-1 lexical retrieval
2026-12-15 | metrics | tokeniser + binary-relevance nDCG@10, Recall@100, MRR@10, top-1, checked against hand-computed values | make retrieval quality a number CI can gate
2026-12-15 | data | BEIR loader (corpus/queries/qrels) + SciFact downloader + value types + tiny offline fixture | load a real benchmark without committing raw data
2026-12-15 | scaffold | pyproject (uv build, ruff, mypy strict, pytest), MIT licence, gitignore, package init | stand up a keyless, CI-checkable lab
