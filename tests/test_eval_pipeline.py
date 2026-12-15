"""The eval pipeline on the fixture, with a deterministic stub reranker (no model, offline).

The key invariant checked here: reranking only reorders the top-k of a pool, so Recall@100 must be
identical for stage-1 and every reranked k. That is the "ceiling" the README talks about.
"""

from pathlib import Path

from reranklab.bm25 import BM25Index
from reranklab.data import load_dataset
from reranklab.eval import evaluate_retriever

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


def _identity_rerank_scores(query: str, docs: list[str]) -> list[float]:
    # Keep stage-1 order: first candidate gets the highest score.
    return [float(len(docs) - i) for i in range(len(docs))]


def test_recall_at_100_is_unchanged_by_reranking():
    ds = load_dataset(FIXTURE, "test")
    bm = BM25Index(ds.documents)
    doc_map = ds.doc_map
    res = evaluate_retriever(
        "BM25",
        bm.search,
        _identity_rerank_scores,
        lambda did: doc_map[did].content,
        ds.queries,
        ds.qrels,
        ks=(2, 5),
    )
    for k in (2, 5):
        assert res.reranked[k].recall100 == res.stage1.recall100


def test_identity_rerank_preserves_stage1_ndcg():
    ds = load_dataset(FIXTURE, "test")
    bm = BM25Index(ds.documents)
    doc_map = ds.doc_map
    res = evaluate_retriever(
        "BM25",
        bm.search,
        _identity_rerank_scores,
        lambda did: doc_map[did].content,
        ds.queries,
        ds.qrels,
        ks=(5,),
    )
    # An identity reranker keeps stage-1 order, so nDCG@10 cannot change.
    assert res.reranked[5].ndcg10 == res.stage1.ndcg10


def test_per_query_records_populated():
    ds = load_dataset(FIXTURE, "test")
    bm = BM25Index(ds.documents)
    doc_map = ds.doc_map
    res = evaluate_retriever(
        "BM25",
        bm.search,
        _identity_rerank_scores,
        lambda did: doc_map[did].content,
        ds.queries,
        ds.qrels,
        ks=(5,),
    )
    assert len(res.per_query[5]) == len([q for q in ds.queries if ds.qrels.get(q.query_id)])
