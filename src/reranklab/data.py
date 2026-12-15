"""Load a BEIR-format dataset (corpus / queries / qrels) and download SciFact on demand.

BEIR lays every dataset out the same way::

    <root>/corpus.jsonl        {"_id", "title", "text"} per line
    <root>/queries.jsonl       {"_id", "text"} per line
    <root>/qrels/train.tsv     query-id  corpus-id  score   (tab-separated, with header)
    <root>/qrels/test.tsv      ...

SciFact qrels are binary (score 1 = relevant). The raw data is downloaded to ``data/`` and is never
committed (see ``.gitignore``). ``tests/fixtures/tiny`` is a hand-built dataset in the same layout so
tests and the CI eval gate run fully offline.
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from reranklab.types import Document, Query

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

# SciFact (Wadden et al., 2020), distributed via BEIR (Thakur et al., 2021).
# Dataset licence: CC BY-NC 2.0. See README "Data and licence".
SCIFACT_LICENCE = "CC BY-NC 2.0"


@dataclass(frozen=True, slots=True)
class Dataset:
    """A loaded BEIR dataset: the corpus, the queries of one split, and that split's qrels."""

    name: str
    documents: list[Document]
    queries: list[Query]
    qrels: dict[str, set[str]]  # query_id -> relevant doc_ids

    @property
    def doc_map(self) -> dict[str, Document]:
        return {d.doc_id: d for d in self.documents}


def download_scifact(data_dir: Path | str = "data") -> Path:
    """Download and unzip SciFact into ``data_dir`` if not already present; return its root path."""
    root = Path(data_dir)
    target = root / "scifact"
    if (target / "corpus.jsonl").exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / "scifact.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(SCIFACT_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root)
    if not (target / "corpus.jsonl").exists():
        raise FileNotFoundError(f"SciFact corpus.jsonl not found under {target} after unzip")
    return target


def load_corpus(root: Path | str) -> list[Document]:
    docs: list[Document] = []
    with (Path(root) / "corpus.jsonl").open(encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            docs.append(
                Document(doc_id=str(row["_id"]), title=row.get("title", ""), text=row.get("text", ""))
            )
    return docs


def _load_queries_raw(root: Path | str) -> dict[str, str]:
    queries: dict[str, str] = {}
    with (Path(root) / "queries.jsonl").open(encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            queries[str(row["_id"])] = row.get("text", "")
    return queries


def load_qrels(root: Path | str, split: str) -> dict[str, set[str]]:
    """Return {query_id: {relevant doc_ids}} for a split, counting score >= 1 as relevant."""
    qrels: dict[str, set[str]] = {}
    path = Path(root) / "qrels" / f"{split}.tsv"
    with path.open(encoding="utf-8") as fh:
        header = fh.readline()  # "query-id corpus-id score"
        if "query-id" not in header:  # no header: rewind and read the first line as data
            fh.seek(0)
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            qid, did, score = parts
            if int(score) >= 1:
                qrels.setdefault(qid, set()).add(did)
    return qrels


def load_dataset(root: Path | str, split: str, *, name: str = "scifact") -> Dataset:
    """Load corpus + the queries that have qrels in ``split`` + that split's qrels."""
    documents = load_corpus(root)
    qrels = load_qrels(root, split)
    all_queries = _load_queries_raw(root)
    queries = [Query(qid, all_queries[qid]) for qid in sorted(qrels) if qid in all_queries]
    return Dataset(name=name, documents=documents, queries=queries, qrels=qrels)
