import pytest

from aitextid import analyze
from aitextid.sqlgen import score_sql

from .conftest import EDGE_CASES


def _texts(samples):
    return [s["text"] for s in samples] + EDGE_CASES


def test_duckdb_matches_python(samples):
    duckdb = pytest.importorskip("duckdb")
    pd = pytest.importorskip("pandas")
    texts = _texts(samples)
    df = pd.DataFrame({"id": range(len(texts)), "text": texts})
    con = duckdb.connect()
    con.register("docs", df)
    res = con.execute(score_sql("docs", "text", "id", dialect="duckdb", detail=True)).df()
    res = res.sort_values("doc_id").reset_index(drop=True)
    for i, t in enumerate(texts):
        a = analyze(t)
        r = res.iloc[i]
        assert (a.score, a.band, a.n_words, a.confidence) == (r.ai_score, r.ai_band, r.n_words, r.confidence), (i, t[:60])
        assert ";".join(a.signals) == (r.signals or ""), (i, t[:60])


def test_bigquery_sql_parses():
    sqlglot = pytest.importorskip("sqlglot")
    sql = score_sql("my-project.my_dataset.articles", "body", "article_id",
                    where="published >= '2024-01-01'", detail=True)
    sqlglot.parse_one(sql, read="bigquery")
    assert "REGEXP_EXTRACT_ALL" in sql and "`my-project.my_dataset.articles`" in sql
    assert sql.isascii()


def test_bigquery_sql_has_no_python_escapes():
    sql = score_sql("p.d.t")
    assert "\\u" not in sql and "\\U" not in sql


def test_paste_expression_matches_python(samples):
    duckdb = pytest.importorskip("duckdb")
    pd = pytest.importorskip("pandas")
    from aitextid.sqlgen import score_expression

    texts = _texts(samples) + [None]
    df = pd.DataFrame({"id": range(len(texts)), "body": texts})
    con = duckdb.connect()
    con.register("docs", df)
    cols = ", ".join(f"{score_expression('body', o, 'duckdb')} AS {o}" for o in ("score", "band", "signals"))
    res = con.execute(f"SELECT id, {cols} FROM docs ORDER BY id").df()
    for i, t in enumerate(texts):
        a = analyze(t)
        assert (a.score, a.band, ";".join(a.signals)) == (res.score[i], res.band[i], res.signals[i] or "")
    n = con.execute(f"SELECT COUNT(*) FROM docs WHERE {score_expression('body', 'score', 'duckdb')} >= 45").fetchone()[0]
    assert n == sum(analyze(t).score >= 45 for t in texts)


def test_paste_expression_bigquery():
    sqlglot = pytest.importorskip("sqlglot")
    from aitextid.sqlgen import PLACEHOLDER, score_expression, udf_file

    for o in ("score", "band", "signals"):
        e = score_expression(output=o)
        assert e.count(PLACEHOLDER) == 1 and e.isascii()
        sqlglot.parse_one(f"SELECT {e} AS x FROM `p.d.t` WHERE {score_expression()} >= 45", read="bigquery")
    for stmt in (s for s in udf_file().split(";\n") if "CREATE" in s):
        sqlglot.parse_one(stmt, read="bigquery")


def test_committed_sql_files_are_current():
    from pathlib import Path

    from aitextid.sqlgen import snippet_file, udf_file

    root = Path(__file__).resolve().parents[1] / "sql"
    for name in ("score", "band", "signals"):
        assert (root / f"ai_{name}.sql").read_text(encoding="utf-8") == snippet_file(name), name
    assert (root / "create_functions.sql").read_text(encoding="utf-8") == udf_file()
