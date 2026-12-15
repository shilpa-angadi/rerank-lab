"""Tokenisation shared by BM25 and the term-overlap signals.

Lower-case, split on non-alphanumeric runs, drop a small English stop-list and single characters.
Deliberately simple and dependency-free so BM25 is fully reproducible and testable offline.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")

# A short, conventional stop-list. Kept small on purpose: an aggressive list hurts BM25 on short
# scientific queries where words like "no" or "not" carry meaning.
_STOPWORD_TEXT = (
    "a an and are as at be by for from has have in is it its of on or that the to was were "
    "will with this these those then than"
)
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def tokenize(text: str) -> list[str]:
    """Return content tokens: lower-cased alphanumeric runs, minus stop-words and single chars."""
    return [t for t in _WORD.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]
