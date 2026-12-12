"""BigQuery helpers.

Two ways to score a BigQuery table:

1. **In-database (recommended for the heuristic score).** Generate SQL with
   ``sqlgen.score_sql`` / ``aitextid sql`` and run it in BigQuery. No data
   leaves BigQuery; scales to billions of rows. ``run_sql_scoring`` below
   does this from Python and can write to a destination table.

2. **Round-trip (needed for model-based tier 2).** Page rows out with the
   BigQuery Storage API, score in Python (heuristic and/or models), and load
   results into a destination table. ``score_table_roundtrip`` does this.

Requires ``pip install "ai-text-identifier[bigquery]"`` and Application
Default Credentials (``gcloud auth application-default login``).
NOTE: not executed against a live BigQuery project when this was written;
the SQL itself is verified (DuckDB parity test + sqlglot BigQuery parse).
"""

from __future__ import annotations

from typing import Callable, Optional

from .sqlgen import score_sql


def run_sql_scoring(source_table: str, text_col: str, id_col: Optional[str] = None,
                    destination: Optional[str] = None, where: Optional[str] = None,
                    project: Optional[str] = None, detail: bool = False,
                    dry_run: bool = False):
    """Run the generated scoring SQL in BigQuery. Returns the QueryJob."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    sql = score_sql(source_table, text_col=text_col, id_col=id_col, where=where, detail=detail)
    cfg = bigquery.QueryJobConfig(dry_run=dry_run, use_query_cache=not dry_run)
    if destination and not dry_run:
        cfg.destination = destination
        cfg.write_disposition = bigquery.WriteDisposition.WRITE_TRUNCATE
    job = client.query(sql, job_config=cfg)
    if dry_run:
        print(f"dry run OK: would process {job.total_bytes_processed:,} bytes")
        return job
    job.result()
    return job


def score_table_roundtrip(source_table: str, destination: str, text_col: str, id_col: str,
                          extra_scorers: Optional[dict[str, Callable[[list[str]], list]]] = None,
                          page_size: int = 10_000, workers: int = 1, project: Optional[str] = None,
                          where: Optional[str] = None) -> int:
    """Stream a table through Python scoring and append results to ``destination``.

    ``extra_scorers`` maps column name -> function(list_of_texts) -> list_of_values,
    e.g. ``{"desklib_p_ai": DesklibClassifier().predict_proba}``.
    """
    import pandas as pd
    from google.cloud import bigquery

    from .batch import score_texts

    client = bigquery.Client(project=project)
    where_sql = f" WHERE {where}" if where else ""
    query = f"SELECT {id_col} AS doc_id, {text_col} AS text FROM `{source_table}`{where_sql}"
    rows = client.query(query).result(page_size=page_size)
    total = 0
    job_cfg = bigquery.LoadJobConfig(write_disposition=bigquery.WriteDisposition.WRITE_APPEND)
    for frame in rows.to_dataframe_iterable():
        texts = frame["text"].fillna("").tolist()
        scored = pd.DataFrame(score_texts(texts, workers=workers), index=frame.index)
        for col, fn in (extra_scorers or {}).items():
            scored[col] = fn(texts)
        out = pd.concat([frame[["doc_id"]], scored], axis=1)
        client.load_table_from_dataframe(out, destination, job_config=job_cfg).result()
        total += len(out)
        print(f"\r{total:,} rows", end="", flush=True)
    print()
    return total
