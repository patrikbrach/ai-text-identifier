import random

import pytest

from aitextid.clusters import cluster_sql

duckdb = pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")

AI_TEMPLATE = (
    "The {place} community garden stands as a testament to the enduring power of collaboration. "
    "Opened on day {day} by volunteer {name}, it plays a pivotal role in fostering a vibrant "
    "neighborhood, highlighting the importance of green spaces. It's important to note that the "
    "garden offers a comprehensive range of workshops, underscoring a broader commitment to "
    "sustainability. Furthermore, plot {plot} showcases robust heirloom tomatoes. In conclusion, "
    "the garden continues to thrive as a seamless blend of nature and community."
)
HUMAN_TEMPLATE = (
    "found a grey cat near {place} on day {day}, very friendly, no collar. had it at my place "
    "overnight, it ate half a can of tuna and slept on the radiator. ask for {name} at flat {plot} pls"
)
WORDS = ("river table seven orange window battery sandwich mountain cable printer garden ticket "
         "kitchen bicycle letter pocket engine yellow summer rabbit marble pencil bridge candle "
         "doctor hammer island jacket lemon needle ocean pepper quilt rocket saddle tunnel violin").split()


def _noise(rng, n_words):
    return " ".join(rng.choice(WORDS) for _ in range(n_words)).capitalize() + "."


def _fill(rng, tpl):
    return tpl.format(place=rng.choice(["north", "east", "river"]), day=rng.randint(1, 28),
                      plot=rng.randint(10, 99), name=rng.choice(["Alex", "Sam", "Jordan", "Taylor"]))


def _dataset(seed=0):
    rng = random.Random(seed)
    rows = []

    def add(key, text, label, emb=None, author=None, day=0):
        i = len(rows)
        rows.append({"id": f"d{i:04d}", "key": key, "text": text, "label": label,
                     "author": author or f"a{i}", "ts": pd.Timestamp("2026-01-01") + pd.Timedelta(days=day),
                     "emb": emb or [rng.gauss(0, 1) for _ in range(8)]})

    for _ in range(15):
        add("A", _fill(rng, AI_TEMPLATE), "template_ai", day=rng.randint(0, 2))
    for _ in range(8):
        add("B", _fill(rng, HUMAN_TEMPLATE), "template_human", day=rng.randint(0, 20))
    add("C", _fill(rng, AI_TEMPLATE), "lone_copy")
    base = [1.0, 0.5, -0.3, 0.8, 0.0, -1.0, 0.2, 0.4]   # paraphrases: no shared wording, close embeddings
    for _ in range(6):
        add("A", _noise(rng, 60), "paraphrase", emb=[b + rng.gauss(0, 0.05) for b in base], day=1)
    for key, n in (("A", 30), ("B", 20), ("C", 10)):
        for _ in range(n):
            add(key, _noise(rng, rng.randint(40, 120)), "background")
    return pd.DataFrame(rows)


def _run(df, **kw):
    con = duckdb.connect()
    con.register("docs", df)
    return con.execute(cluster_sql("docs", dialect="duckdb", **kw)).df()


def _members(df, **kw):
    m = _run(df, id_col="id", group_col="key", output="members", **kw)
    return m.merge(df[["id", "label"]], left_on="doc_id", right_on="id")


@pytest.mark.parametrize("seed", range(5))
def test_members_recover_planted_lexical_clusters(seed):
    m = _members(_dataset(seed))
    for label, size in (("template_ai", 15), ("template_human", 8)):
        sub = m[m.label == label]
        assert sub.cluster_id.nunique() == 1, label
        assert int(sub.cluster_size.iloc[0]) == size, label
    assert int(m[m.label == "lone_copy"].cluster_size.iloc[0]) == 1   # never joins across keys
    assert (m[m.label == "background"].cluster_size == 1).all()


def test_cluster_report_ranks_ai_template_first():
    c = _run(_dataset(), id_col="id", group_col="key", time_col="ts", sender_col="author")
    assert list(c.grp[:2]) == ["A", "B"]
    top = c.iloc[0]
    assert top.n_docs == 15 and top.ai_share == 1.0 and top.n_senders == 15
    assert top.span_hours <= 48 and top.cluster_score > c.iloc[1].cluster_score
    assert c.iloc[1].ai_share == 0.0


def test_semantic_channel_finds_paraphrases():
    df = _dataset()
    m = _members(df, time_col="ts", embedding_col="emb", cosine_threshold=0.95)
    sub = m[m.label == "paraphrase"]
    assert sub.cluster_id.nunique() == 1 and int(sub.cluster_size.iloc[0]) == 6
    m2 = _members(df)
    assert (m2[m2.label == "paraphrase"].cluster_size == 1).all()


def test_bigquery_cluster_sql_parses():
    sqlglot = pytest.importorskip("sqlglot")
    for out in ("clusters", "members"):
        sql = cluster_sql("my_project.my_dataset.my_table", id_col="id", text_col="text_column",
                          group_col="category", time_col="created_at", sender_col="author",
                          embedding_col="emb", where="created_at >= '2026-01-01'", output=out)
        sqlglot.parse_one(sql, read="bigquery")
        assert "FARM_FINGERPRINT" in sql and "ML.DISTANCE" in sql
