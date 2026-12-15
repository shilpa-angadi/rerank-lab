"""BM25 lexical retrieval, hand-written (BM25 Okapi), so stage-1 lexical is reproducible and offline.

Standard parameters k1=1.5, b=0.75. Postings are precomputed once at index time; a query scores only
the documents that contain at least one query term, which keeps 300 queries over ~5k docs fast.
"""

from __future__ import annotations

import math
from collections import defaultdict

from reranklab.text import tokenize
from reranklab.types import Document, ScoredDoc

K1 = 1.5
B = 0.75


class BM25Index:
    """An inverted index with BM25 Okapi scoring over a fixed document set."""

    def __init__(self, documents: list[Document], *, k1: float = K1, b: float = B) -> None:
        self._k1 = k1
        self._b = b
        self._docs = list(documents)
        self._doc_ids = [d.doc_id for d in self._docs]
        tokenised = [tokenize(d.content) for d in self._docs]
        self._doc_len = [len(toks) for toks in tokenised]
        n = len(self._docs)
        self._avgdl = (sum(self._doc_len) / n) if n else 0.0
        # term -> list of (doc_index, term_frequency)
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, toks in enumerate(tokenised):
            tf: dict[str, int] = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, freq in tf.items():
                self._postings[t].append((i, freq))
        # idf with the BM25 "plus 1" floor so no term can push a score negative.
        self._idf: dict[str, float] = {}
        for term, postings in self._postings.items():
            df = len(postings)
            self._idf[term] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score_map(self, query: str) -> dict[str, float]:
        """BM25 score for every document that shares a term with the query (others score 0)."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for doc_idx, freq in postings:
                dl = self._doc_len[doc_idx]
                denom = freq + self._k1 * (1.0 - self._b + self._b * dl / (self._avgdl or 1.0))
                scores[doc_idx] += idf * (freq * (self._k1 + 1.0)) / denom
        return {self._doc_ids[i]: s for i, s in scores.items()}

    def search(self, query: str, top_k: int) -> list[ScoredDoc]:
        scored = self.score_map(query)
        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
        return [ScoredDoc(doc_id, score) for doc_id, score in ranked[:top_k]]
