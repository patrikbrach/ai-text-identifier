"""Text statistics.

Two groups:

* ``sql_features``  - everything the score depends on. Each one has an exact
  BigQuery twin in ``bigquery.py`` (same regexes, same arithmetic), so a text
  gets the same score in Python and in SQL.
* ``extra_features`` - Python-only diagnostics (type-token ratio, contraction
  rate, n-gram repetition). Reported, never scored.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

from .catalog import RULES, VOCAB_PATTERN

_FLAGS = re.ASCII
WORD_RE = re.compile(r"\S+", _FLAGS)
SENTENCE_RE = re.compile(r"[^.!?\n]*[A-Za-z][^.!?\n]*", _FLAGS)
LINE_RE = re.compile(r"[^\n]*[A-Za-z][^\n]*", _FLAGS)
VOCAB_RE = re.compile(VOCAB_PATTERN, _FLAGS | re.IGNORECASE)

MIN_SENTENCES_FOR_CV = 5
MIN_PARAGRAPHS_FOR_CV = 4


def _compile(rule) -> re.Pattern:
    flags = _FLAGS
    if not rule.case_sensitive:
        flags |= re.IGNORECASE
    if rule.multiline:
        flags |= re.MULTILINE
    return re.compile(rule.pattern, flags)


COMPILED = tuple((r, _compile(r)) for r in RULES)


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def _cv(values: list[int], min_n: int) -> Optional[float]:
    """Sample coefficient of variation (STDDEV_SAMP / AVG), None if too few."""
    if len(values) < min_n:
        return None
    mean = sum(values) / len(values)
    if mean == 0:
        return None
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var) / mean


def rule_counts(text: str) -> dict[str, int]:
    return {rule.id: len(rx.findall(text)) for rule, rx in COMPILED}


def sql_features(text: str) -> dict:
    sentences = [count_words(s) for s in SENTENCE_RE.findall(text)]
    paragraphs = [count_words(p) for p in LINE_RE.findall(text)]
    return {
        "n_words": count_words(text),
        "n_sentences": len(sentences),
        "sentence_cv": _cv(sentences, MIN_SENTENCES_FOR_CV),
        "n_paragraphs": len(paragraphs),
        "paragraph_cv": _cv(paragraphs, MIN_PARAGRAPHS_FOR_CV),
        "vocab_hits": len(VOCAB_RE.findall(text)),
    }


_TOKEN_RE = re.compile(r"[a-z]+(?:['’][a-z]+)?")
_CONTRACTION_RE = re.compile(r"\b[a-z]+['’](?:t|s|re|ve|ll|d|m)\b")


def extra_features(text: str) -> dict:
    lower = text.lower()
    tokens = _TOKEN_RE.findall(lower)
    n = len(tokens)
    # moving-average type-token ratio, window 50 (length-robust lexical diversity)
    if n >= 50:
        w = 50
        ttrs = [len(set(tokens[i:i + w])) / w for i in range(0, n - w + 1, 10)]
        mattr = sum(ttrs) / len(ttrs)
    else:
        mattr = (len(set(tokens)) / n) if n else None
    # share of 6-grams that occur more than once (degenerate repetition)
    grams = [tuple(tokens[i:i + 6]) for i in range(max(0, n - 5))]
    rep6 = None
    if grams:
        c = Counter(grams)
        rep6 = sum(v for v in c.values() if v > 1) / len(grams)
    return {
        "mattr": None if mattr is None else round(mattr, 4),
        "contractions_per_1k": round(len(_CONTRACTION_RE.findall(lower)) / max(n, 1) * 1000, 2),
        "repeated_6gram_share": None if rep6 is None else round(rep6, 4),
        "mean_word_len": round(sum(map(len, tokens)) / n, 3) if n else None,
    }
