import re

import pytest

from aitextid.catalog import RULES, TIERS, VOCAB_PATTERN
from aitextid.features import COMPILED
from aitextid.sqlgen import rule_re2, to_re2


def test_ids_unique_and_tiers_valid():
    ids = [r.id for r in RULES]
    assert len(ids) == len(set(ids))
    assert all(r.tier in TIERS for r in RULES)


@pytest.mark.parametrize("rule,rx", COMPILED, ids=[r.id for r, _ in COMPILED])
def test_python_pattern_constraints(rule, rx):
    assert rx.groups == 0, "use (?:...) - BigQuery allows at most one capture group"
    assert rx.search("") is None, "pattern must not match the empty string"
    for bad in ("(?=", "(?!", "(?<=", "(?<!", "(?P<", "\\1"):
        assert bad not in rule.pattern, f"RE2 does not support {bad}"


def test_vocab_pattern_has_no_groups():
    assert re.compile(VOCAB_PATTERN).groups == 0


def test_re2_compiles_every_pattern():
    re2 = pytest.importorskip("re2")
    for r in RULES:
        assert re2.compile(rule_re2(r)).groups == 0, r.id
    re2.compile(to_re2(VOCAB_PATTERN, case_sensitive=False))


def test_to_re2_is_ascii():
    for r in RULES:
        assert rule_re2(r).isascii(), r.id


@pytest.mark.parametrize("rule_id,text", [
    ("chatbot_citation_markup", "growth was 14% citeturn0search3 last year"),
    ("chatbot_citation_markup", "see oaicite:2 here"),
    ("ai_tracking_param", "https://ex.com/a?utm_source=chatgpt.com"),
    ("ai_self_reference", "As an AI language model, I cannot do that."),
    ("knowledge_cutoff", "As of my last knowledge update in 2023, the firm"),
    ("chatbot_wrapper", "I hope this helps! Let me know."),
    ("chatbot_wrapper", "Certainly! Here’s a draft."),
    ("placeholder_text", "Contact [Your Name] at [Insert email]."),
    ("significance_inflation", "The bridge stands as a testament to engineering."),
    ("superficial_ing_tail", "It was painted blue, symbolizing the sea."),
    ("negative_parallelism", "It’s not just a tool, it’s a movement."),
    ("copula_avoidance", "The hall serves as a venue for concerts."),
    ("inline_header_list", "- **Speed:** fast"),
    ("title_case_heading", "## Strategic Negotiations And Global Partnerships"),
])
def test_rule_fires(rule_id, text):
    rx = dict((r.id, c) for r, c in COMPILED)[rule_id]
    assert rx.search(text), (rule_id, text)


@pytest.mark.parametrize("rule_id,text", [
    ("title_case_heading", "## Strategic negotiations and partnerships"),
    ("ai_self_reference", "As an AI researcher she published widely."),
    ("placeholder_text", "See reference [3] and [12]."),
    ("chatbot_citation_markup", "We will return to this in turn 3."),
])
def test_rule_does_not_fire(rule_id, text):
    rx = dict((r.id, c) for r, c in COMPILED)[rule_id]
    assert not rx.search(text), (rule_id, text)
