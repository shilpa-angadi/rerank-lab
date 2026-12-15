"""Dense retrieval: cosine nearest neighbours over model2vec static embeddings.

The corpus is embedded once into an L2-normalised matrix, so a query search is a single dense
matrix-vector product. No ANN index: at SciFact's ~5k-document scale an exact dot product is both
faster to build and exact, and the point of the lab is reranking quality, not ANN engineering.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from reranklab.embeddings import embed
from reranklab.types import Document, ScoredDoc


class DenseIndex:
    """Exact cosine retrieval over a fixed document set."""

    def __init__(self, documents: list[Document]) -> None:
        self._docs = list(documents)
        self._doc_ids = [d.doc_id for d in self._docs]
        self._matrix: NDArray[np.float32] = (
            embed([d.content for d in self._docs])
            if self._docs
            else np.zeros((0, 1), dtype=np.float32)
        )

    def score_map(self, query: str) -> dict[str, float]:
        if not self._docs:
            return {}
        q = embed([query])[0]
        sims = self._matrix @ q
        return {self._doc_ids[i]: float(sims[i]) for i in range(len(self._doc_ids))}

    def search(self, query: str, top_k: int) -> list[ScoredDoc]:
        if not self._docs:
            return []
        q = embed([query])[0]
        sims = self._matrix @ q
        order = np.argsort(-sims, kind="stable")[:top_k]
        return [ScoredDoc(self._doc_ids[i], float(sims[i])) for i in order]
