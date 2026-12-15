"""Dense embeddings via model2vec static vectors: real semantics, no torch, no API key.

The model (``potion-base-8M``, distilled from a sentence transformer) is ~30 MB and loaded once,
lazily, so importing this module stays cheap. This is the same dense encoder used in rag-eval-lab,
chosen here so stage-1 dense retrieval is fast enough to embed the whole SciFact corpus on a laptop.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

MODEL_NAME = "minishlab/potion-base-8M"


@lru_cache(maxsize=1)
def _get_model() -> Any:
    from model2vec import StaticModel

    return StaticModel.from_pretrained(MODEL_NAME)


def embed(texts: list[str]) -> NDArray[np.float32]:
    """Embed and L2-normalise, so a dot product between rows is cosine similarity."""
    vectors = np.asarray(_get_model().encode(texts), dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return cast("NDArray[np.float32]", vectors / norms)
