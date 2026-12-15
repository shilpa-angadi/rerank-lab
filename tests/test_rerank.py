"""The reranker: k handling (offline, stubbed scores) and a real cross-encoder ordering check."""

import pytest

from reranklab.rerank import CrossEncoderReranker
from reranklab.types import ScoredDoc

POOL = [ScoredDoc(f"d{i}", score=10.0 - i) for i in range(5)]  # stage-1 order d0..d4
CONTENT = {f"d{i}": f"document {i}" for i in range(5)}


def test_rerank_reorders_only_the_head_and_keeps_the_tail():
    reranker = CrossEncoderReranker()
    # Stub: give the head higher scores to later candidates, so the head order reverses.
    scores_by_doc = {"d0": 0.1, "d1": 0.2, "d2": 0.3}  # head = d0,d1,d2 for k=3

    def fake_score(query: str, docs: list[str]) -> list[float]:
        # docs come in as "document N"; map back to the score for dN
        return [scores_by_doc[f"d{d.split()[-1]}"] for d in docs]

    reranker.score = fake_score  # type: ignore[method-assign]
    out = reranker.rerank("q", POOL, lambda did: CONTENT[did], k=3)

    assert len(out) == len(POOL)  # full pool returned
    assert [sd.doc_id for sd in out[:3]] == ["d2", "d1", "d0"]  # head reordered by stub score desc
    assert [sd.doc_id for sd in out[3:]] == ["d3", "d4"]  # tail untouched, original order


def test_rerank_k_zero_is_a_noop():
    reranker = CrossEncoderReranker()
    reranker.score = lambda query, docs: [1.0 for _ in docs]  # type: ignore[method-assign]
    out = reranker.rerank("q", POOL, lambda did: CONTENT[did], k=0)
    assert [sd.doc_id for sd in out] == [sd.doc_id for sd in POOL]


def test_rerank_k_larger_than_pool_reranks_everything():
    reranker = CrossEncoderReranker()
    reranker.score = lambda query, docs: [float(i) for i in range(len(docs))]  # type: ignore[method-assign]
    out = reranker.rerank("q", POOL, lambda did: CONTENT[did], k=100)
    assert len(out) == len(POOL)
    assert out[0].doc_id == "d4"  # last doc got the highest stub score


@pytest.mark.model
def test_cross_encoder_orders_a_hand_made_pair_set():
    reranker = CrossEncoderReranker()
    query = "How many people live in Berlin?"
    docs = [
        "Paris is the capital of France.",
        "The population of Berlin is about 3.7 million people.",
        "Berlin is known for its museums and nightlife.",
    ]
    scores = reranker.score(query, docs)
    assert scores[1] == max(scores)  # the population sentence wins
    assert scores[0] == min(scores)  # the wrong-city sentence loses
