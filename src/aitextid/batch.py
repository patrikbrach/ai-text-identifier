"""Score large volumes of text: in-memory lists, DataFrames, or files streamed
in batches (CSV/TSV, JSONL, Parquet, or a folder of .txt files).

Two engines:
  * ``python`` - multiprocessing over ``scorer.analyze`` (full detail, extras)
  * ``duckdb`` - runs the generated SQL in DuckDB (RE2, multithreaded). Same
                 scores; fastest for big Parquet/CSV files on one machine.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator, Optional

from .catalog import RULES
from .scorer import analyze

BASE_COLS = ["ai_score", "ai_band", "confidence", "n_words", "signals"]


def _row(text: Optional[str], detail: bool = False, extras: bool = False) -> dict:
    a = analyze(text, extras=extras)
    out = {
        "ai_score": a.score,
        "ai_band": a.band,
        "confidence": a.confidence,
        "n_words": a.n_words,
        "signals": ";".join(a.signals),
    }
    if detail:
        out.update({
            "content": a.breakdown["content"],
            "vocab": a.breakdown["vocab"],
            "rhythm": a.breakdown["rhythm"],
            "vocab_hits": a.features["vocab_hits"],
            "sentence_cv": a.features["sentence_cv"],
            "paragraph_cv": a.features["paragraph_cv"],
        })
        out.update({f"r_{r.id}": a.counts[r.id] for r in RULES})
    if extras and a.extras:
        out.update(a.extras)
    return out


def _row_star(args):
    return _row(*args)


def score_texts(
    texts: Iterable[Optional[str]],
    workers: int = 1,
    detail: bool = False,
    extras: bool = False,
    chunksize: int = 64,
) -> list[dict]:
    """Score an iterable of strings. ``workers > 1`` uses processes."""
    texts = list(texts)
    if workers <= 1 or len(texts) < 2 * chunksize:
        return [_row(t, detail, extras) for t in texts]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_row_star, ((t, detail, extras) for t in texts), chunksize=chunksize))


def score_dataframe(df, text_col: str = "text", workers: int = 1, detail: bool = False,
                    extras: bool = False):
    """Return a copy of ``df`` with score columns appended."""
    import pandas as pd

    rows = score_texts(df[text_col].tolist(), workers=workers, detail=detail, extras=extras)
    scored = pd.DataFrame(rows, index=df.index)
    return pd.concat([df, scored], axis=1)


# ---------------------------------------------------------------- file I/O
def _iter_batches(path: Path, text_col: str, batch_size: int) -> Iterator:
    import pandas as pd

    suffix = path.suffix.lower()
    if path.is_dir():
        files = sorted(p for p in path.rglob("*.txt"))
        for i in range(0, len(files), batch_size):
            chunk = files[i:i + batch_size]
            yield pd.DataFrame({
                "path": [str(p) for p in chunk],
                text_col: [p.read_text(encoding="utf-8", errors="replace") for p in chunk],
            })
    elif suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for rb in pf.iter_batches(batch_size=batch_size):
            yield rb.to_pandas()
    elif suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        yield from pd.read_csv(path, sep=sep, chunksize=batch_size)
    elif suffix in (".jsonl", ".ndjson"):
        yield from pd.read_json(path, lines=True, chunksize=batch_size)
    elif suffix == ".txt":
        yield pd.DataFrame({text_col: [path.read_text(encoding="utf-8", errors="replace")]})
    else:
        raise ValueError(f"unsupported input: {path}")


class _Writer:
    def __init__(self, path: Path):
        self.path = path
        self.suffix = path.suffix.lower()
        self._pq = None
        self._first = True
        if path.exists():
            path.unlink()

    def write(self, df) -> None:
        if self.suffix == ".parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.Table.from_pandas(df, preserve_index=False)
            if self._pq is None:
                self._pq = pq.ParquetWriter(self.path, table.schema)
            self._pq.write_table(table.cast(self._pq.schema))
        elif self.suffix in (".csv", ".tsv"):
            df.to_csv(self.path, mode="a", header=self._first, index=False,
                      sep="\t" if self.suffix == ".tsv" else ",")
        elif self.suffix in (".jsonl", ".ndjson"):
            with open(self.path, "a", encoding="utf-8") as fh:
                for rec in df.to_dict(orient="records"):
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        else:
            raise ValueError(f"unsupported output: {self.path}")
        self._first = False

    def close(self) -> None:
        if self._pq is not None:
            self._pq.close()


def score_file(
    in_path: str | os.PathLike,
    out_path: str | os.PathLike,
    text_col: str = "text",
    keep_cols: Optional[list[str]] = None,
    workers: int = 1,
    batch_size: int = 5000,
    detail: bool = False,
    extras: bool = False,
    drop_text: bool = True,
    progress: bool = True,
) -> int:
    """Stream ``in_path`` -> ``out_path`` in batches. Returns rows written."""
    import pandas as pd

    in_path, out_path = Path(in_path), Path(out_path)
    writer = _Writer(out_path)
    total = 0
    ex = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for df in _iter_batches(in_path, text_col, batch_size):
            if text_col not in df.columns:
                raise KeyError(f"column {text_col!r} not found; have {list(df.columns)}")
            texts = df[text_col].astype("string").fillna("").tolist()
            args = ((t, detail, extras) for t in texts)
            rows = list(ex.map(_row_star, args, chunksize=64)) if ex else [_row_star(a) for a in args]
            scored = pd.DataFrame(rows, index=df.index)
            base = df if keep_cols is None else df[[c for c in keep_cols if c in df.columns]]
            if drop_text and text_col in base.columns:
                base = base.drop(columns=[text_col])
            writer.write(pd.concat([base, scored], axis=1))
            total += len(df)
            if progress:
                print(f"\r{total:,} rows scored", end="", flush=True)
    finally:
        writer.close()
        if ex:
            ex.shutdown()
        if progress:
            print()
    return total


def score_file_duckdb(
    in_path: str | os.PathLike,
    out_path: str | os.PathLike,
    text_col: str = "text",
    id_col: Optional[str] = None,
    detail: bool = False,
    threads: Optional[int] = None,
) -> int:
    """Score a Parquet/CSV/JSONL file entirely inside DuckDB."""
    import duckdb

    from .sqlgen import score_sql

    in_path, out_path = str(in_path), str(out_path)
    readers = {".parquet": "read_parquet", ".csv": "read_csv_auto", ".tsv": "read_csv_auto",
               ".jsonl": "read_json_auto", ".ndjson": "read_json_auto"}
    ext = Path(in_path).suffix.lower()
    if ext not in readers:
        raise ValueError(f"duckdb engine supports {sorted(readers)}; got {ext}")
    src = f"{readers[ext]}('{in_path.replace(chr(39), chr(39) * 2)}')"
    sql = score_sql(src, text_col=text_col, id_col=id_col, dialect="duckdb", detail=detail)
    fmt = {".parquet": "PARQUET", ".csv": "CSV", ".jsonl": "JSON", ".ndjson": "JSON"}[Path(out_path).suffix.lower()]
    con = duckdb.connect()
    if threads:
        con.execute(f"SET threads TO {int(threads)}")
    con.execute("SET preserve_insertion_order = true")
    con.execute(f"COPY ({sql}) TO '{out_path.replace(chr(39), chr(39) * 2)}' (FORMAT {fmt})")
    return con.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0]
