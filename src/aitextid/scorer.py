"""Heuristic AI-text score (0-100) built from the rule catalogue and features.

The score is *evidence of AI writing style*, not proof of authorship. It is
designed to rank large volumes of text so humans (or a heavier model) can
look at the top of the list. See README for measured accuracy.

Every term below is mirrored 1:1 in ``bigquery.py``. If you change a
constant or formula here, the parity test will fail until SQL matches.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

from .catalog import RULES, TIERS
from .features import extra_features, rule_counts, sql_features

# ---- tunable constants (shared with the SQL generator) --------------------
PARAMS = {
    "min_eff_words": 150,     # short texts are scored as if they had 150 words
    "hit_cap": 5,             # max hits per rule that count toward density
    "density_scale": 0.5,     # weighted hits per 1k words -> points
    "density_cap": 10.0,
    "content_cap": 50.0,
    "vocab_floor": 2.0,       # AI-vocabulary hits per 1k words tolerated for free
    "vocab_slope": 2.5,
    "vocab_cap": 25.0,
    "burst_ref": 0.55,        # sentence-length CV at/above this = no rhythm points
    "burst_span": 0.30,
    "burst_points": 5.0,
    "para_ref": 0.50,         # paragraph-length CV at/above this = no points
    "para_span": 0.30,
    "para_points": 12.0,
    "floor_one_decisive": 65,
    "floor_two_decisive": 85,
}

# (exclusive upper bound, label); mirrored in SQL. Set from the dev split of
# the Human Detectors corpus: human p95 = 20, human max = 33, AI median = 22.
BANDS = (
    (15, "no_signals"),
    (30, "weak_signals"),
    (45, "notable_signals"),
    (65, "likely_ai"),
)
TOP_BAND = "very_likely_ai"


def band(score: int) -> str:
    for upper, name in BANDS:
        if score < upper:
            return name
    return TOP_BAND


def confidence(n_words: int) -> str:
    if n_words < 100:
        return "low"
    if n_words < 300:
        return "medium"
    return "high"


def _clip01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def compute_score(counts: dict[str, int], feats: dict, p: dict = PARAMS) -> dict:
    """Pure function of rule counts + sql_features -> score breakdown."""
    eff = max(feats["n_words"], p["min_eff_words"])

    diversity = 0.0
    weighted_hits = 0.0
    decisive = 0
    for rule in RULES:
        c = counts.get(rule.id, 0)
        if c <= 0 or rule.tier == "info":
            continue
        first, per_hit = TIERS[rule.tier]
        diversity += first
        weighted_hits += per_hit * min(c, p["hit_cap"])
        if rule.tier == "decisive":
            decisive += 1
    density = min(p["density_cap"], weighted_hits / eff * 1000 * p["density_scale"])
    content = min(p["content_cap"], diversity + density)

    vocab_rate = feats["vocab_hits"] / eff * 1000
    vocab = min(p["vocab_cap"], max(0.0, vocab_rate - p["vocab_floor"]) * p["vocab_slope"])

    cv = feats["sentence_cv"]
    burst = 0.0 if cv is None else _clip01((p["burst_ref"] - cv) / p["burst_span"]) * p["burst_points"]
    pcv = feats["paragraph_cv"]
    para = 0.0 if pcv is None else _clip01((p["para_ref"] - pcv) / p["para_span"]) * p["para_points"]
    rhythm = burst + para

    raw = min(100.0, content + vocab + rhythm)
    score = int(math.floor(raw + 0.5))  # half away from zero, like SQL ROUND
    if decisive >= 2:
        score = max(score, p["floor_two_decisive"])
    elif decisive == 1:
        score = max(score, p["floor_one_decisive"])
    return {
        "score": score,
        "content": round(content, 3),
        "vocab": round(vocab, 3),
        "rhythm": round(rhythm, 3),
        "decisive_rules": decisive,
        "vocab_per_1k": round(vocab_rate, 3),
        "em_dash_per_1k": round(counts.get("em_dash", 0) / eff * 1000, 3),
    }


@dataclass
class Analysis:
    score: int
    band: str
    confidence: str
    n_words: int
    signals: list[str]
    breakdown: dict
    counts: dict = field(repr=False)
    features: dict = field(repr=False)
    extras: Optional[dict] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return asdict(self)


def analyze(text: Optional[str], extras: bool = False) -> Analysis:
    text = text or ""
    counts = rule_counts(text)
    feats = sql_features(text)
    bd = compute_score(counts, feats)
    signals = [f"{r.id}:{counts[r.id]}" for r in RULES if counts[r.id] > 0]
    return Analysis(
        score=bd["score"],
        band=band(bd["score"]),
        confidence=confidence(feats["n_words"]),
        n_words=feats["n_words"],
        signals=signals,
        breakdown=bd,
        counts=counts,
        features=feats,
        extras=extra_features(text) if extras else None,
    )
