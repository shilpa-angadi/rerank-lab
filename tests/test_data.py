"""The BEIR loader on the offline fixture: counts, qrels and the doc map."""

from pathlib import Path

from reranklab.data import load_dataset, load_qrels

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


def test_load_fixture_counts():
    ds = load_dataset(FIXTURE, "test")
    assert len(ds.documents) == 8
    # queries are the test-split queries that have qrels: q1..q4
    assert {q.query_id for q in ds.queries} == {"q1", "q2", "q3", "q4"}
    assert ds.qrels["q2"] == {"d4", "d8"}
    assert ds.qrels["q3"] == {"d1", "d2"}


def test_doc_map_roundtrip():
    ds = load_dataset(FIXTURE, "test")
    assert ds.doc_map["d3"].title == "The Python language"
    assert "readable syntax" in ds.doc_map["d3"].content


def test_qrels_split_separation():
    test = load_qrels(FIXTURE, "test")
    train = load_qrels(FIXTURE, "train")
    assert set(test) == {"q1", "q2", "q3", "q4"}
    assert set(train) == {"q5", "q6"}
    assert test.keys().isdisjoint(train.keys())
