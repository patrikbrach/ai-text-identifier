"""Command line interface: ``aitextid <command>``.

  check   explain one text (string, file or stdin)
  score   score a file/folder in batches (CSV, TSV, JSONL, Parquet, .txt dir)
  sql     print scoring SQL for BigQuery (or DuckDB)
  rules   list the rule catalogue
  ml      add model-based scores (needs the [ml] extra)
  snippet      print a paste-in SQL expression (or CREATE FUNCTION statements)
  cluster-sql  print SQL that finds groups of similar texts per key
  clusters     run that clustering locally with DuckDB on a file
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__


def _cmd_check(a) -> int:
    from .scorer import analyze

    if a.file:
        text = Path(a.file).read_text(encoding="utf-8", errors="replace")
    elif a.text:
        text = a.text
    else:
        text = sys.stdin.read()
    res = analyze(text, extras=True)
    if a.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"AI score   : {res.score}/100  ({res.band}, confidence {res.confidence}, {res.n_words} words)")
    b = res.breakdown
    print(f"breakdown  : content {b['content']} + vocabulary {b['vocab']} + rhythm {b['rhythm']}"
          f"  (decisive rules: {b['decisive_rules']})")
    f = res.features
    print(f"features   : AI-vocab {b['vocab_per_1k']}/1k words, sentence CV {f['sentence_cv']}, "
          f"paragraph CV {f['paragraph_cv']}, em dash {b['em_dash_per_1k']}/1k")
    print(f"extras     : {res.extras}")
    if res.signals:
        from .catalog import RULES_BY_ID

        print("signals    :")
        for s in res.signals:
            rid, n = s.split(":")
            r = RULES_BY_ID[rid]
            print(f"  [{r.tier:8s}] {rid} x{n} - {r.description}")
    print("\nA score is evidence of AI writing style, not proof of authorship.")
    return 0


def _cmd_score(a) -> int:
    from .batch import score_file, score_file_duckdb

    if a.engine == "duckdb":
        n = score_file_duckdb(a.input, a.output, text_col=a.text_col, id_col=a.id_col,
                              detail=a.detail, threads=a.workers)
    else:
        keep = [c.strip() for c in a.keep.split(",")] if a.keep else None
        n = score_file(a.input, a.output, text_col=a.text_col, keep_cols=keep,
                       workers=a.workers, batch_size=a.batch_size, detail=a.detail,
                       extras=a.extras, drop_text=not a.keep_text)
    print(f"wrote {n:,} rows -> {a.output}")
    return 0


def _cmd_sql(a) -> int:
    from .sqlgen import score_sql

    sql = score_sql(a.table, text_col=a.text_col, id_col=a.id_col, dialect=a.dialect,
                    where=a.where, detail=a.detail)
    if a.out:
        Path(a.out).write_text(sql, encoding="utf-8")
        print(f"wrote {a.out}")
    else:
        print(sql)
    return 0


def _cmd_snippet(a) -> int:
    from .sqlgen import score_expression, udf_file

    if a.udf:
        print(udf_file(a.udf))
    else:
        print(score_expression(a.column, a.output))
    return 0


def _cmd_rules(a) -> int:
    from .catalog import AI_VOCABULARY, RULES, TIERS

    print("| id | tier | points (first/per hit) | category | sources | description |")
    print("|---|---|---|---|---|---|")
    for r in RULES:
        f, h = TIERS[r.tier]
        print(f"| `{r.id}` | {r.tier} | {f:g}/{h:g} | {r.category} | {', '.join(r.sources)} | {r.description} |")
    print(f"\nAI vocabulary (density-scored): {len(AI_VOCABULARY)} stems")
    return 0


def _cmd_ml(a) -> int:
    import pandas as pd

    from .batch import _Writer, _iter_batches

    if a.model == "desklib":
        from .models import DesklibClassifier

        m = DesklibClassifier(device=a.device)

        def fn(texts):
            return pd.DataFrame({"desklib_p_ai": m.predict_proba(texts)})
    else:
        from .models import ZeroShotPair

        m = ZeroShotPair(device=a.device)

        def fn(texts):
            return pd.DataFrame(m.score(texts))

    w = _Writer(Path(a.output))
    n = 0
    try:
        for df in _iter_batches(Path(a.input), a.text_col, a.batch_size):
            texts = df[a.text_col].astype("string").fillna("").tolist()
            res = fn(texts)
            res.index = df.index
            w.write(pd.concat([df.drop(columns=[a.text_col]), res], axis=1))
            n += len(df)
            print(f"\r{n:,} rows", end="", flush=True)
    finally:
        w.close()
    print(f"\nwrote {n:,} rows -> {a.output}")
    return 0


def _cluster_kwargs(a) -> dict:
    return dict(id_col=a.id_col, text_col=a.text_col, group_col=a.group_col, time_col=a.time_col,
                sender_col=a.sender_col, embedding_col=a.embedding_col, where=a.where, output=a.output,
                jaccard_threshold=a.jaccard, cosine_threshold=a.cosine, min_cluster_size=a.min_size,
                semantic_window_hours=a.window_hours)


def _cmd_cluster_sql(a) -> int:
    from .clusters import cluster_sql

    sql = cluster_sql(a.table, dialect=a.dialect, **_cluster_kwargs(a))
    if a.out:
        Path(a.out).write_text(sql, encoding="utf-8")
        print(f"wrote {a.out}")
    else:
        print(sql)
    return 0


def _cmd_clusters(a) -> int:
    from .clusters import run_clusters_duckdb

    n = run_clusters_duckdb(a.input, a.output_file, **_cluster_kwargs(a))
    print(f"wrote {n:,} rows -> {a.output_file}")
    return 0


def _add_cluster_args(p) -> None:
    p.add_argument("--id-col", required=True, help="unique document id")
    p.add_argument("--text-col", default="text")
    p.add_argument("--group-col", help="optional key; clusters never cross keys")
    p.add_argument("--time-col", help="timestamp; enables span/burst and the semantic time window")
    p.add_argument("--sender-col", help="sender/account; counts distinct senders per cluster")
    p.add_argument("--embedding-col", help="ARRAY<FLOAT64> column; enables the semantic channel")
    p.add_argument("--where")
    p.add_argument("--output", choices=["clusters", "members"], default="clusters")
    p.add_argument("--jaccard", type=float, default=0.3, help="lexical similarity threshold")
    p.add_argument("--cosine", type=float, default=0.90, help="semantic similarity threshold")
    p.add_argument("--min-size", type=int, default=3)
    p.add_argument("--window-hours", type=int, default=24 * 7, help="semantic pairs must be this close in time")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="aitextid", description="AI TEXT IDENTIFIER " + __version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="explain one text")
    c.add_argument("text", nargs="?")
    c.add_argument("-f", "--file")
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=_cmd_check)

    s = sub.add_parser("score", help="score a file or folder in batches")
    s.add_argument("input")
    s.add_argument("output", help=".parquet, .csv, .tsv or .jsonl")
    s.add_argument("--text-col", default="text")
    s.add_argument("--id-col", help="(duckdb engine) id column to carry through")
    s.add_argument("--keep", help="comma-separated input columns to keep (python engine; default: all but text)")
    s.add_argument("--keep-text", action="store_true", help="keep the text column in the output")
    s.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    s.add_argument("--batch-size", type=int, default=5000)
    s.add_argument("--detail", action="store_true", help="add per-rule counts and features")
    s.add_argument("--extras", action="store_true", help="add Python-only diagnostics (MATTR etc.)")
    s.add_argument("--engine", choices=["python", "duckdb"], default="python")
    s.set_defaults(fn=_cmd_score)

    q = sub.add_parser("sql", help="generate scoring SQL")
    q.add_argument("--table", required=True, help="e.g. my-project.my_dataset.articles")
    q.add_argument("--text-col", default="text")
    q.add_argument("--id-col")
    q.add_argument("--where")
    q.add_argument("--dialect", choices=["bigquery", "duckdb"], default="bigquery")
    q.add_argument("--detail", action="store_true")
    q.add_argument("--out")
    q.set_defaults(fn=_cmd_sql)

    sn = sub.add_parser("snippet", help="paste-in BigQuery expression for SELECT/WHERE")
    sn.add_argument("--column", default="text_column", help="your text column")
    sn.add_argument("--output", choices=["score", "band", "signals"], default="score")
    sn.add_argument("--udf", metavar="DATASET", help="print CREATE FUNCTION statements instead")
    sn.set_defaults(fn=_cmd_snippet)

    r = sub.add_parser("rules", help="list the rule catalogue (markdown)")
    r.set_defaults(fn=_cmd_rules)

    m = sub.add_parser("ml", help="model-based scores (pip install .[ml])")
    m.add_argument("input")
    m.add_argument("output")
    m.add_argument("--model", choices=["desklib", "zeroshot"], default="desklib")
    m.add_argument("--text-col", default="text")
    m.add_argument("--batch-size", type=int, default=256)
    m.add_argument("--device")
    m.set_defaults(fn=_cmd_ml)

    cs = sub.add_parser("cluster-sql", help="SQL: clusters of similar texts per group")
    cs.add_argument("--table", required=True)
    cs.add_argument("--dialect", choices=["bigquery", "duckdb"], default="bigquery")
    cs.add_argument("--out")
    _add_cluster_args(cs)
    cs.set_defaults(fn=_cmd_cluster_sql)

    cl = sub.add_parser("clusters", help="run clustering locally (DuckDB) on a file")
    cl.add_argument("input")
    cl.add_argument("output_file", help=".parquet, .csv or .jsonl")
    _add_cluster_args(cl)
    cl.set_defaults(fn=_cmd_clusters)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
