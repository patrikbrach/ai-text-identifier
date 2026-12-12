"""Generate SQL that reproduces ``scorer.analyze`` inside a database.

Three shapes of output, all from the same rule catalogue and PARAMS:
  * ``score_sql``        - a full query that scores every row of a table
  * ``score_expression`` - one scalar expression to paste into SELECT / WHERE
  * ``udf_file``         - CREATE FUNCTION statements wrapping the expression

Dialects:
  * ``bigquery`` - Google BigQuery Standard SQL (production target)
  * ``duckdb``   - DuckDB, which also uses RE2. Used by the parity tests and
                   handy for scoring local Parquet/CSV files at SQL speed.

Both dialects are generated from the same rule catalogue and PARAMS, so
Python, DuckDB and BigQuery agree on every score (verified in tests against
DuckDB; BigQuery output is syntax-checked with sqlglot).
"""

from __future__ import annotations

import re

from . import __version__
from .catalog import RULES, TIERS, VOCAB_PATTERN, Rule
from .features import MIN_PARAGRAPHS_FOR_CV, MIN_SENTENCES_FOR_CV
from .scorer import BANDS, PARAMS, TOP_BAND

WORD = r"\S+"
SENTENCE = r"[^.!?\n]*[A-Za-z][^.!?\n]*"
LINE = r"[^\n]*[A-Za-z][^\n]*"

_PY_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})|\\U([0-9a-fA-F]{8})")


def to_re2(pattern: str, case_sensitive: bool = True, multiline: bool = False) -> str:
    """Python-pattern -> RE2 pattern with inline flags and ASCII-only text."""
    out = _PY_ESCAPE.sub(lambda m: "\\x{%X}" % int(m.group(1) or m.group(2), 16), pattern)
    out = "".join(c if ord(c) < 128 else "\\x{%X}" % ord(c) for c in out)
    flags = ("" if case_sensitive else "i") + ("m" if multiline else "")
    return (f"(?{flags})" if flags else "") + out


def rule_re2(rule: Rule) -> str:
    return to_re2(rule.pattern, rule.case_sensitive, rule.multiline)


class _Dialect:
    name = ""

    def lit(self, pattern: str) -> str:  # regex string literal
        raise NotImplementedError

    def n_matches(self, expr: str, pattern: str) -> str:
        return f"ARRAY_LENGTH(REGEXP_EXTRACT_ALL({expr}, {self.lit(pattern)}))"

    def segment_lengths(self, expr: str, seg_pattern: str) -> str:
        raise NotImplementedError

    def list_stats(self, col: str) -> tuple[str, str, str]:
        raise NotImplementedError

    def to_int(self, expr: str) -> str:
        raise NotImplementedError

    def join_signals(self, items: list[str]) -> str:
        raise NotImplementedError

    def table(self, name: str) -> str:
        raise NotImplementedError


class BigQuery(_Dialect):
    name = "bigquery"

    def lit(self, pattern: str) -> str:
        if '"""' in pattern or pattern.endswith('"') or pattern.endswith("\\"):
            raise ValueError(f"pattern cannot be embedded as raw string: {pattern!r}")
        return f'r"""{pattern}"""'

    def segment_lengths(self, expr, seg_pattern):
        return (f"ARRAY(SELECT {self.n_matches('seg', WORD)} "
                f"FROM UNNEST(REGEXP_EXTRACT_ALL({expr}, {self.lit(seg_pattern)})) AS seg)")

    def list_stats(self, col):
        return (f"ARRAY_LENGTH({col})",
                f"(SELECT AVG(x) FROM UNNEST({col}) AS x)",
                f"(SELECT STDDEV_SAMP(x) FROM UNNEST({col}) AS x)")

    def to_int(self, expr):
        return f"CAST({expr} AS INT64)"

    def join_signals(self, items):
        return f"ARRAY_TO_STRING(ARRAY(SELECT s FROM UNNEST([{', '.join(items)}]) AS s WHERE s IS NOT NULL), ';')"

    def table(self, name):
        return f"`{name}`"


class DuckDB(_Dialect):
    name = "duckdb"

    def lit(self, pattern):
        return "'" + pattern.replace("'", "''") + "'"

    def segment_lengths(self, expr, seg_pattern):
        return (f"list_transform(regexp_extract_all({expr}, {self.lit(seg_pattern)}), "
                f"lambda seg: {self.n_matches('seg', WORD)})")

    def list_stats(self, col):
        return (f"len({col})", f"list_avg({col})", f"list_stddev_samp({col})")

    def to_int(self, expr):
        return f"CAST({expr} AS BIGINT)"

    def join_signals(self, items):
        return f"array_to_string(list_filter([{', '.join(items)}], lambda s: s IS NOT NULL), ';')"

    def table(self, name):
        return name


DIALECTS = {"bigquery": BigQuery(), "duckdb": DuckDB()}


def _num(x: float) -> str:
    return repr(float(x))


def _parts(d: _Dialect, text: str) -> dict:
    """SQL fragments shared by the table query and the paste-in expression."""
    p = PARAMS
    feats = [
        f"{d.n_matches(text, WORD)} AS n_words",
        f"{d.n_matches(text, to_re2(VOCAB_PATTERN, case_sensitive=False))} AS vocab_hits",
        f"{d.segment_lengths(text, SENTENCE)} AS sent_lens",
        f"{d.segment_lengths(text, LINE)} AS para_lens",
    ] + [f"{d.n_matches(text, rule_re2(r))} AS r_{r.id}" for r in RULES]
    sn, smean, ssd = d.list_stats("sent_lens")
    pn, pmean, psd = d.list_stats("para_lens")
    scored = [r for r in RULES if r.tier != "info"]
    stats = [
        f"GREATEST(n_words, {p['min_eff_words']}) AS eff",
        f"IF({sn} >= {MIN_SENTENCES_FOR_CV} AND {smean} > 0, {ssd} / {smean}, NULL) AS sentence_cv",
        f"IF({pn} >= {MIN_PARAGRAPHS_FOR_CV} AND {pmean} > 0, {psd} / {pmean}, NULL) AS paragraph_cv",
        "(" + " + ".join(f"IF(r_{r.id} > 0, {_num(TIERS[r.tier][0])}, 0)" for r in scored) + ") AS diversity",
        "(" + " + ".join(f"{_num(TIERS[r.tier][1])} * LEAST(r_{r.id}, {p['hit_cap']})" for r in scored) + ") AS weighted_hits",
        "(" + " + ".join(f"IF(r_{r.id} > 0, 1, 0)" for r in scored if r.tier == "decisive") + ") AS decisive",
    ]
    terms = [
        f"LEAST({_num(p['content_cap'])}, diversity + LEAST({_num(p['density_cap'])}, weighted_hits / eff * 1000 * {_num(p['density_scale'])})) AS content",
        f"LEAST({_num(p['vocab_cap'])}, GREATEST(0.0, vocab_hits / eff * 1000 - {_num(p['vocab_floor'])}) * {_num(p['vocab_slope'])}) AS vocab",
        f"IFNULL(LEAST(1.0, GREATEST(0.0, ({_num(p['burst_ref'])} - sentence_cv) / {_num(p['burst_span'])})) * {_num(p['burst_points'])}, 0.0)"
        f" + IFNULL(LEAST(1.0, GREATEST(0.0, ({_num(p['para_ref'])} - paragraph_cv) / {_num(p['para_span'])})) * {_num(p['para_points'])}, 0.0) AS rhythm",
    ]
    base = f"{d.to_int('FLOOR(LEAST(100.0, content + vocab + rhythm) + 0.5)')} AS base_score"
    final = (f"CASE WHEN decisive >= 2 THEN GREATEST(base_score, {p['floor_two_decisive']}) "
             f"WHEN decisive = 1 THEN GREATEST(base_score, {p['floor_one_decisive']}) ELSE base_score END")
    cast = "VARCHAR" if d.name == "duckdb" else "STRING"
    signals = d.join_signals([
        f"IF(r_{r.id} > 0, CONCAT('{r.id}:', CAST(r_{r.id} AS {cast})), NULL)" for r in RULES])
    return {"feats": feats, "stats": stats, "terms": terms, "base": base, "final": final, "signals": signals}


def band_case(score: str) -> str:
    return ("CASE " + " ".join(f"WHEN {score} < {upper} THEN '{name}'" for upper, name in BANDS)
            + f" ELSE '{TOP_BAND}' END")


def score_sql(
    table: str,
    text_col: str = "text",
    id_col: str | None = None,
    dialect: str = "bigquery",
    where: str | None = None,
    detail: bool = False,
) -> str:
    """Return a SELECT that scores every row of ``table``.

    Output columns: doc_id, ai_score, ai_band, confidence, n_words, signals
    (+ every rule count and feature when ``detail``).
    """
    d = DIALECTS[dialect]
    q = _parts(d, "text")
    id_expr = id_col if id_col else "ROW_NUMBER() OVER ()"
    where_sql = f"\n  WHERE {where}" if where else ""
    detail_cols = ""
    if detail:
        detail_cols = ",\n  " + ",\n  ".join(
            ["vocab_hits", "sentence_cv", "paragraph_cv", "content", "vocab", "rhythm"]
            + [f"r_{r.id}" for r in RULES])
    nl = ",\n    "
    return f"""-- Generated by aitextid {__version__} ({d.name}).
-- Heuristic AI-writing score, identical to aitextid.scorer.analyze().
-- A high score is evidence of AI *style*, not proof of authorship.
WITH src AS (
  SELECT {id_expr} AS doc_id, COALESCE({text_col}, '') AS text
  FROM {d.table(table)}{where_sql}
),
f AS (
  SELECT
    doc_id,
    {nl.join(q['feats'])}
  FROM src
),
s AS (
  SELECT
    *,
    {nl.join(q['stats'])}
  FROM f
),
t AS (
  SELECT
    *,
    {nl.join(q['terms'])}
  FROM s
),
u AS (
  SELECT *, {q['final']} AS ai_score
  FROM (SELECT *, {q['base']} FROM t) AS b
)
SELECT
  doc_id,
  ai_score,
  {band_case('ai_score')} AS ai_band,
  CASE WHEN n_words < 100 THEN 'low' WHEN n_words < 300 THEN 'medium' ELSE 'high' END AS confidence,
  n_words,
  {q['signals']} AS signals{detail_cols}
FROM u
"""


PLACEHOLDER = "text_column"


def score_expression(column: str = PLACEHOLDER, output: str = "score", dialect: str = "bigquery") -> str:
    """One self-contained scalar expression for a SELECT list or WHERE clause.

    ``output``: 'score' (INT64 0-100), 'band' (STRING) or 'signals' (STRING,
    e.g. 'chatbot_wrapper:1;significance_inflation:2').
    """
    d = DIALECTS[dialect]
    q = _parts(d, "t")
    top = {"score": q["final"], "band": band_case(f"({q['final']})"), "signals": q["signals"]}[output]
    src = (f"UNNEST([COALESCE({column}, '')]) AS t" if dialect == "bigquery"
           else f"(SELECT COALESCE({column}, '') AS t) AS src")
    i1, i2, i3, i4 = "  ", "    ", "      ", "        "
    j = lambda xs, ind: (",\n" + ind).join(xs)  # noqa: E731
    return f"""(
{i1}SELECT {top}
{i1}FROM (SELECT *, {q['base']}
{i1}FROM (SELECT *,
{i2}{j(q['terms'], i2)}
{i1}FROM (SELECT *,
{i3}{j(q['stats'], i3)}
{i1}FROM (SELECT
{i4}{j(q['feats'], i4)}
{i1}FROM {src}
{i1}) AS f) AS s) AS v) AS b
)"""


def snippet_file(output: str = "score") -> str:
    """Paste-ready BigQuery file with usage notes."""
    what = {"score": "AI-style score 0-100 (INT64)",
            "band": "AI-style band (no_signals / weak_signals / notable_signals / likely_ai / very_likely_ai)",
            "signals": "which rules fired, e.g. 'chatbot_wrapper:1;significance_inflation:2'"}[output]
    example = {"score": "WHERE <paste> >= 45", "band": "SELECT <paste> AS ai_band",
               "signals": "SELECT <paste> AS ai_signals"}[output]
    return (f"-- {what}. BigQuery. Generated by aitextid {__version__}.\n"
            f"-- 1) Paste this whole file (comments included) into your query.   2) Use it like:  {example}\n"
            f"-- 3) Replace {PLACEHOLDER} (appears once, near the end) with your text column.\n"
            f"-- A high score is evidence of AI writing STYLE, not proof of authorship.\n"
            + score_expression(PLACEHOLDER, output) + "\n")


def udf_file(dataset: str = "your_dataset") -> str:
    """CREATE FUNCTION statements so queries can call ai_score(col) etc."""
    out = [f"-- Run once in BigQuery to create reusable functions (replace {dataset}).",
           f"-- Then: SELECT * FROM my_table WHERE {dataset}.ai_score(my_text_column) >= 45",
           f"-- Generated by aitextid {__version__}.", ""]
    types = {"score": "INT64", "band": "STRING", "signals": "STRING"}
    for name, typ in types.items():
        out.append(f"CREATE OR REPLACE FUNCTION `{dataset}.ai_{name}`(text STRING) RETURNS {typ} AS (\n"
                   + score_expression("text", name) + "\n);\n")
    return "\n".join(out)
