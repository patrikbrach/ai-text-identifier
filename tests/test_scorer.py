from aitextid import analyze
from aitextid.scorer import BANDS, TOP_BAND, band, compute_score


def test_empty_and_none():
    for t in ("", None, "   "):
        a = analyze(t)
        assert a.score == 0 and a.band == "no_signals" and a.n_words == 0


def test_samples_rank_ai_above_human(samples):
    s = {x["id"]: analyze(x["text"]).score for x in samples}
    assert s["ai_chat_residue"] >= 85            # several decisive families
    assert s["ai_markdown_listicle"] >= 45
    assert s["human_news"] < 30
    assert s["human_casual"] < 30


def test_bands_are_monotonic():
    names = [band(x) for x in range(0, 101)]
    order = [n for _, n in BANDS] + [TOP_BAND]
    assert [order.index(n) for n in names] == sorted(order.index(n) for n in names)


def test_decisive_floor():
    feats = {"n_words": 500, "vocab_hits": 0, "sentence_cv": None, "paragraph_cv": None}
    one = compute_score({"ai_tracking_param": 1}, feats)
    two = compute_score({"ai_tracking_param": 1, "knowledge_cutoff": 1}, feats)
    assert one["score"] >= 65 and two["score"] >= 85


def test_info_rules_never_score():
    feats = {"n_words": 500, "vocab_hits": 0, "sentence_cv": None, "paragraph_cv": None}
    assert compute_score({"curly_quotes": 50, "em_dash": 50, "rule_of_three": 9}, feats)["score"] == 0


def test_confidence_by_length():
    assert analyze("word " * 50).confidence == "low"
    assert analyze("word " * 200).confidence == "medium"
    assert analyze("word " * 400).confidence == "high"


def test_extras():
    a = analyze("the cat sat on the mat. " * 20, extras=True)
    assert a.extras["repeated_6gram_share"] > 0.5
