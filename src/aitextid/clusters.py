"""Find groups of near-identical or paraphrased texts within each group key.

Why: a single text's AI score is weak evidence. Many near-identical, AI-styled
texts under the same key in a short time window is much stronger evidence of
templated or mass-generated text, and the similarity part works in any language.

Pipeline (one SQL statement, BigQuery or DuckDB):

  1. Per-document AI-style score (``sqlgen.score_sql``).
  2. Lexical channel, language-agnostic: word 3-gram shingles (texts with
     >= ``min_tokens`` words) -> MinHash signature (``num_perm`` XOR-seeded
     hashes) -> LSH bands -> candidates within the same group -> verified when
     estimated Jaccard >= ``jaccard_threshold``. Catches templates and
     copy-paste with edits. Defaults (64 perms, 32 bands of 2) give ~99%
     candidate recall at Jaccard 0.4; unrelated texts sit near 0.0-0.05.
  3. Semantic channel (optional): if the table has an embedding column,
     pairs in the same group (and time window) with cosine >= ``cosine_threshold``.
     Catches paraphrased LLM variants that share few exact phrases.
  4. Connected components by ``propagation_steps`` rounds of min-label propagation.
  5. Cluster report: size, senders, time span, AI-style share, length
     homogeneity, and a transparent (uncalibrated) cluster score.
"""

from __future__ import annotations

from typing import Optional

from .sqlgen import score_sql

AI_SHARE_THRESHOLD = 45  # ai_score at/above this counts as AI-styled ("notable_signals" and up)


class _BQ:
    name = "bigquery"

    def lit(self, s):
        return f'r"""{s}"""'

    def table(self, t):
        return f"`{t}`"

    def hash(self, x):
        return f"FARM_FINGERPRINT({x})"

    def xor(self, a, b):
        return f"({a} ^ {b})"

    def div(self, a, b):
        return f"DIV({a}, {b})"

    def str(self, x):
        return f"CAST({x} AS STRING)"

    def seeds(self, k):
        return f"UNNEST(GENERATE_ARRAY(0, {k - 1})) AS k"

    def len(self, x):
        return f"ARRAY_LENGTH({x})"

    def shingles(self, tok):
        return (f"ARRAY(SELECT CONCAT({tok}[OFFSET(i)], ' ', {tok}[OFFSET(i + 1)], ' ', {tok}[OFFSET(i + 2)]) "
                f"FROM UNNEST(GENERATE_ARRAY(0, ARRAY_LENGTH({tok}) - 3)) AS i)")

    def unnest_as(self, arr, alias):
        return f"UNNEST({arr}) AS {alias}"

    def cosine(self, a, b):
        return f"(1 - ML.DISTANCE({a}, {b}, 'COSINE'))"

    def epoch(self, x):
        return f"UNIX_SECONDS(CAST({x} AS TIMESTAMP))"

    def sample_ids(self, col, n):
        return f"ARRAY_AGG({col} ORDER BY {col} LIMIT {n})"

    def any_value(self, x):
        return f"ANY_VALUE({x})"


class _Duck(_BQ):
    name = "duckdb"

    def lit(self, s):
        return "'" + s.replace("'", "''") + "'"

    def table(self, t):
        return t

    def hash(self, x):
        return f"hash({x})"

    def xor(self, a, b):
        return f"xor({a}, {b})"

    def div(self, a, b):
        return f"({a} // {b})"

    def str(self, x):
        return f"CAST({x} AS VARCHAR)"

    def seeds(self, k):
        return f"range(0, {k}) AS t(k)"

    def len(self, x):
        return f"len({x})"

    def shingles(self, tok):
        return (f"list_transform(range(0, len({tok}) - 2), "
                f"lambda i: {tok}[i + 1] || ' ' || {tok}[i + 2] || ' ' || {tok}[i + 3])")

    def unnest_as(self, arr, alias):
        return f"UNNEST({arr}) AS u({alias})"

    def cosine(self, a, b):
        return f"list_cosine_similarity({a}, {b})"

    def epoch(self, x):
        return f"epoch(CAST({x} AS TIMESTAMP))"

    def sample_ids(self, col, n):
        return f"list({col} ORDER BY {col})[1:{n}]"

    def any_value(self, x):
        return f"any_value({x})"


_D = {"bigquery": _BQ(), "duckdb": _Duck()}


def cluster_sql(
    table: str,
    id_col: str,
    text_col: str = "text",
    group_col: Optional[str] = None,
    time_col: Optional[str] = None,
    sender_col: Optional[str] = None,
    embedding_col: Optional[str] = None,
    dialect: str = "bigquery",
    where: Optional[str] = None,
    output: str = "clusters",
    num_perm: int = 64,
    bands: int = 32,
    jaccard_threshold: float = 0.3,
    min_tokens: int = 8,
    cosine_threshold: float = 0.90,
    semantic_window_hours: int = 24 * 7,
    min_cluster_size: int = 3,
    propagation_steps: int = 6,
) -> str:
    """SQL returning one row per cluster (``output='clusters'``) or per document
    (``output='members'``). ``id_col`` must be unique."""
    if num_perm % bands:
        raise ValueError("num_perm must be divisible by bands")
    if output not in ("clusters", "members"):
        raise ValueError("output must be 'clusters' or 'members'")
    d = _D[dialect]
    rows = num_perm // bands
    grp = group_col or "'all'"
    ts = time_col or "CAST(NULL AS TIMESTAMP)"
    snd = sender_col or "CAST(NULL AS " + ("STRING" if dialect == "bigquery" else "VARCHAR") + ")"
    where_sql = f"\n  WHERE {where}" if where else ""

    scores = score_sql(table, text_col=text_col, id_col=id_col, dialect=dialect, where=where)
    scores = "\n".join("    " + line for line in scores.splitlines() if not line.startswith("--"))

    semantic_cte = ""
    edge_union = ""
    if embedding_col:
        window = ""
        if time_col:
            window = f"\n      AND ABS({d.epoch('a.ts')} - {d.epoch('b.ts')}) <= {int(semantic_window_hours) * 3600}"
        semantic_cte = f""",
sem_edges AS (
  SELECT a.doc_id AS a, b.doc_id AS b, 'semantic' AS channel
  FROM src AS a
  JOIN src AS b
    ON a.grp = b.grp AND a.doc_id < b.doc_id
      AND a.emb IS NOT NULL AND b.emb IS NOT NULL{window}
  WHERE {d.cosine('a.emb', 'b.emb')} >= {float(cosine_threshold)}
)"""
        edge_union = "\n  UNION ALL SELECT a, b, channel FROM sem_edges"

    emb_select = f", {embedding_col} AS emb" if embedding_col else ""

    labels = ["lab0 AS (\n  SELECT doc_id, doc_id AS lab FROM (SELECT a AS doc_id FROM e UNION DISTINCT SELECT b FROM e) AS n\n)"
              if dialect == "bigquery" else
              "lab0 AS (\n  SELECT doc_id, doc_id AS lab FROM (SELECT a AS doc_id FROM e UNION SELECT b FROM e) AS n\n)"]
    for i in range(1, propagation_steps + 1):
        labels.append(
            f"lab{i} AS (\n"
            f"  SELECT x.doc_id, LEAST(x.lab, MIN(y.lab)) AS lab\n"
            f"  FROM lab{i - 1} AS x JOIN e ON e.a = x.doc_id JOIN lab{i - 1} AS y ON y.doc_id = e.b\n"
            f"  GROUP BY x.doc_id, x.lab\n)")
    last = f"lab{propagation_steps}"
    labels_sql = ",\n".join(labels)

    sql = f"""-- Generated by aitextid clusters ({d.name}). Finds clusters of similar texts per group.
-- Lexical: MinHash {num_perm} perms, {bands} bands x {rows} rows, Jaccard >= {jaccard_threshold}.
-- {'Semantic: cosine >= ' + str(cosine_threshold) + ' on ' + embedding_col if embedding_col else 'Semantic channel off (no embedding column).'}
-- cluster_score is an uncalibrated ranking aid; inspect clusters before acting.
WITH src AS (
  SELECT {id_col} AS doc_id, {grp} AS grp, {ts} AS ts, {snd} AS sender,
         COALESCE({text_col}, '') AS text{emb_select}
  FROM {d.table(table)}{where_sql}
),
scores AS (
{scores}
),
toks AS (
  SELECT doc_id, grp, {d.shingles('tok')} AS sh
  FROM (SELECT doc_id, grp, REGEXP_EXTRACT_ALL(LOWER(text), {d.lit(r'[\p{L}\p{N}]+')}) AS tok FROM src) AS t0
  WHERE {d.len('tok')} >= {int(min_tokens)}
),
shingle_hashes AS (
  SELECT DISTINCT doc_id, grp, {d.hash('shingle')} AS h
  FROM toks CROSS JOIN {d.unnest_as('sh', 'shingle')}
),
seeds AS (
  SELECT k, {d.hash(f"CONCAT('aitextid-seed-', {d.str('k')})")} AS seed FROM {d.seeds(num_perm)}
),
sig AS (
  SELECT doc_id, grp, k, MIN({d.xor('h', 'seed')}) AS m
  FROM shingle_hashes CROSS JOIN seeds
  GROUP BY doc_id, grp, k
),
band_keys AS (
  SELECT doc_id, grp, {d.div('k', rows)} AS band,
         {d.hash(f"STRING_AGG({d.str('m')}, ',' ORDER BY k)")} AS bkey
  FROM sig
  GROUP BY doc_id, grp, {d.div('k', rows)}
),
candidates AS (
  SELECT DISTINCT doc_id AS a, rep AS b
  FROM (SELECT doc_id, MIN(doc_id) OVER (PARTITION BY grp, band, bkey) AS rep FROM band_keys) AS r
  WHERE doc_id != rep
),
lex_edges AS (
  SELECT c.a, c.b, 'lexical' AS channel
  FROM candidates AS c
  JOIN sig AS sa ON sa.doc_id = c.a
  JOIN sig AS sb ON sb.doc_id = c.b AND sb.k = sa.k
  GROUP BY c.a, c.b
  HAVING SUM(CASE WHEN sa.m = sb.m THEN 1 ELSE 0 END) / {float(num_perm)} >= {float(jaccard_threshold)}
){semantic_cte},
edges AS (
  SELECT a, b, channel FROM lex_edges{edge_union}
),
e AS (
  SELECT a, b FROM edges UNION ALL SELECT b AS a, a AS b FROM edges
),
{labels_sql},
members AS (
  SELECT s.doc_id, s.grp, s.ts, s.sender, s.text,
         COALESCE(l.lab, s.doc_id) AS cluster_id,
         sc.ai_score, sc.ai_band, sc.n_words, sc.signals
  FROM src AS s
  LEFT JOIN {last} AS l ON l.doc_id = s.doc_id
  LEFT JOIN scores AS sc ON sc.doc_id = s.doc_id
),
sized AS (
  SELECT *, COUNT(*) OVER (PARTITION BY grp, cluster_id) AS cluster_size,
            COUNT(*) OVER (PARTITION BY grp) AS group_docs
  FROM members
)"""
    if output == "members":
        return sql + """
SELECT doc_id, grp, cluster_id, cluster_size, ts, sender, ai_score, ai_band, n_words, signals
FROM sized
ORDER BY grp, cluster_size DESC, cluster_id, doc_id
"""
    return sql + f""",
edge_counts AS (
  SELECT m.cluster_id,
         SUM(CASE WHEN ed.channel = 'lexical' THEN 1 ELSE 0 END) AS lexical_edges,
         SUM(CASE WHEN ed.channel = 'semantic' THEN 1 ELSE 0 END) AS semantic_edges
  FROM edges AS ed JOIN members AS m ON m.doc_id = ed.a
  GROUP BY m.cluster_id
),
agg AS (
  SELECT
    grp, cluster_id,
    COUNT(*) AS n_docs,
    MAX(group_docs) AS group_docs,
    COUNT(DISTINCT sender) AS n_senders,
    MIN(ts) AS first_ts,
    MAX(ts) AS last_ts,
    (MAX({d.epoch('ts')}) - MIN({d.epoch('ts')})) / 3600.0 AS span_hours,
    AVG(ai_score) AS avg_ai_score,
    AVG(CASE WHEN ai_score >= {AI_SHARE_THRESHOLD} THEN 1.0 ELSE 0.0 END) AS ai_share,
    AVG(n_words) AS avg_words,
    STDDEV_SAMP(n_words) / NULLIF(AVG(n_words), 0) AS words_cv,
    {d.sample_ids('doc_id', 20)} AS sample_doc_ids,
    {d.any_value('SUBSTR(text, 1, 300)')} AS sample_text
  FROM sized
  WHERE cluster_size >= {int(min_cluster_size)}
  GROUP BY grp, cluster_id
)
SELECT
  a.grp, a.cluster_id, a.n_docs,
  ROUND(a.n_docs / a.group_docs, 4) AS share_of_group,
  a.n_senders, a.first_ts, a.last_ts, ROUND(a.span_hours, 1) AS span_hours,
  ROUND(a.avg_ai_score, 1) AS avg_ai_score, ROUND(a.ai_share, 3) AS ai_share,
  ROUND(a.avg_words, 1) AS avg_words, ROUND(a.words_cv, 3) AS words_cv,
  COALESCE(ec.lexical_edges, 0) AS lexical_edges, COALESCE(ec.semantic_edges, 0) AS semantic_edges,
  CAST(ROUND(100 * (
      0.45 * a.ai_share
    + 0.25 * LEAST(1.0, LN(a.n_docs) / LN(50.0))
    + 0.15 * (1 - LEAST(1.0, COALESCE(a.words_cv, 0.6) / 0.6))
    + 0.15 * COALESCE(1 - LEAST(1.0, a.span_hours / 720.0), 0.0)
  )) AS {'INT64' if dialect == 'bigquery' else 'BIGINT'}) AS cluster_score,
  a.sample_doc_ids, a.sample_text
FROM agg AS a
LEFT JOIN edge_counts AS ec ON ec.cluster_id = a.cluster_id
ORDER BY cluster_score DESC, a.n_docs DESC
"""


def run_clusters_duckdb(in_path: str, out_path: str, **kwargs) -> int:
    """Run ``cluster_sql`` with DuckDB on a local Parquet/CSV/JSONL file."""
    from pathlib import Path

    import duckdb

    readers = {".parquet": "read_parquet", ".csv": "read_csv_auto", ".tsv": "read_csv_auto",
               ".jsonl": "read_json_auto", ".ndjson": "read_json_auto"}
    ext = Path(in_path).suffix.lower()
    if ext not in readers:
        raise ValueError(f"unsupported input {ext}")
    con = duckdb.connect()
    con.execute(f"CREATE VIEW docs AS SELECT * FROM {readers[ext]}('{str(in_path).replace(chr(39), chr(39) * 2)}')")
    sql = cluster_sql("docs", dialect="duckdb", **kwargs)
    fmt = {".parquet": "PARQUET", ".csv": "CSV", ".jsonl": "JSON", ".ndjson": "JSON"}[Path(out_path).suffix.lower()]
    con.execute(f"COPY ({sql}) TO '{str(out_path).replace(chr(39), chr(39) * 2)}' (FORMAT {fmt})")
    return con.execute(f"SELECT COUNT(*) FROM ({sql}) AS q").fetchone()[0]
