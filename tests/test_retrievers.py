"""Stage-1 retrievers and hybrid fusion on the offline fixture."""

from pathlib import Path

import pytest

from reranklab.bm25 import BM25Index
from reranklab.data import load_dataset
from reranklab.dense import DenseIndex
from reranklab.hybrid import HybridRetriever
from reranklab.tune import select_alpha

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


def _docs():
    return load_dataset(FIXTURE, "test").documents


def test_bm25_ranks_lexical_match_first():
    bm = BM25Index(_docs())
    top = bm.search("readable syntax programming language", 3)
    assert top[0].doc_id == "d3"  # "The Python language" has all these words


def test_bm25_disjoint_query_scores_nothing():
    bm = BM25Index(_docs())
    assert bm.search("quantum chromodynamics lattice", 5) == []


def test_dense_retrieves_semantic_match():
    dn = DenseIndex(_docs())
    top = [sd.doc_id for sd in dn.search("a pet animal in the home", 3)]
    assert "d1" in top or "d2" in top  # cats/dogs are the pet docs


def test_hybrid_alpha_bounds():
    bm = BM25Index(_docs())
    dn = DenseIndex(_docs())
    with pytest.raises(ValueError):
        HybridRetriever(bm, dn, alpha=1.5)


def test_hybrid_endpoints_match_single_retrievers_order():
    docs = _docs()
    bm = BM25Index(docs)
    dn = DenseIndex(docs)
    q = "brewed drink from roasted beans"
    # alpha=0 is pure BM25 ranking; alpha=1 is pure dense ranking
    bm_only = [sd.doc_id for sd in HybridRetriever(bm, dn, alpha=0.0).search(q, 5)]
    dn_only = [sd.doc_id for sd in HybridRetriever(bm, dn, alpha=1.0).search(q, 5)]
    assert bm_only[0] == bm.search(q, 5)[0].doc_id
    assert dn_only[0] == dn.search(q, 5)[0].doc_id


def test_select_alpha_returns_grid_point():
    docs = _docs()
    bm = BM25Index(docs)
    dn = DenseIndex(docs)
    dev = load_dataset(FIXTURE, "train")
    sweep = select_alpha(bm, dn, dev.queries, dev.qrels)
    assert 0.0 <= sweep.best_alpha <= 1.0
    assert len(sweep.grid) == 11
    assert all(0.0 <= v <= 1.0 for _, v in sweep.grid)
