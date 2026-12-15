"""Metrics checked against values computed by hand, so a wrong formula fails here first."""

import math

import pytest

from reranklab.metrics import ndcg_at_k, recall_at_k, reciprocal_rank_at_k, top1

RANKED = ["a", "b", "c", "d"]
RELEVANT = {"b", "d"}  # at ranks 2 and 4


def test_recall_at_k():
    assert recall_at_k(RANKED, RELEVANT, 1) == 0.0  # only "a" seen
    assert recall_at_k(RANKED, RELEVANT, 2) == 0.5  # "b" of {b,d}
    assert recall_at_k(RANKED, RELEVANT, 4) == 1.0
    assert recall_at_k(RANKED, set(), 4) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank_at_k(RANKED, RELEVANT, 10) == 0.5  # first relevant at rank 2
    assert reciprocal_rank_at_k(RANKED, RELEVANT, 1) == 0.0  # none in top 1
    assert reciprocal_rank_at_k(["b"], RELEVANT, 10) == 1.0


def test_top1():
    assert top1(RANKED, RELEVANT) == 0.0  # "a" not relevant
    assert top1(["b", "a"], RELEVANT) == 1.0
    assert top1([], RELEVANT) == 0.0


def test_ndcg_hand_computed():
    # DCG = 1/log2(2+1) + 1/log2(4+1); IDCG = 1/log2(2) + 1/log2(3)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(RANKED, RELEVANT, 4) == pytest.approx(dcg / idcg)


def test_ndcg_perfect_and_empty():
    assert ndcg_at_k(["b", "d", "a", "c"], RELEVANT, 4) == pytest.approx(1.0)
    assert ndcg_at_k(RANKED, set(), 4) == 0.0
    assert ndcg_at_k([], RELEVANT, 4) == 0.0
