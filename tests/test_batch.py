import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from aitextid import analyze  # noqa: E402
from aitextid.batch import score_dataframe, score_file, score_file_duckdb, score_texts  # noqa: E402


def _df(samples):
    return pd.DataFrame({"id": [s["id"] for s in samples], "text": [s["text"] for s in samples]})


def test_score_texts_parallel_equals_serial(samples):
    texts = [s["text"] for s in samples] * 40
    assert score_texts(texts, workers=1) == score_texts(texts, workers=2, chunksize=8)


def test_score_dataframe(samples):
    out = score_dataframe(_df(samples), detail=True)
    assert list(out["ai_score"]) == [analyze(s["text"]).score for s in samples]
    assert "r_chatbot_wrapper" in out.columns


@pytest.mark.parametrize("src_ext,dst_ext", [(".csv", ".parquet"), (".jsonl", ".csv"), (".parquet", ".jsonl")])
def test_score_file_roundtrip(tmp_path, samples, src_ext, dst_ext):
    df = _df(samples)
    src = tmp_path / f"in{src_ext}"
    {".csv": lambda: df.to_csv(src, index=False),
     ".jsonl": lambda: df.to_json(src, orient="records", lines=True),
     ".parquet": lambda: df.to_parquet(src)}[src_ext]()
    dst = tmp_path / f"out{dst_ext}"
    n = score_file(src, dst, batch_size=2, progress=False)
    assert n == len(samples)
    back = {".csv": pd.read_csv, ".parquet": pd.read_parquet,
            ".jsonl": lambda p: pd.read_json(p, lines=True)}[dst_ext](dst)
    assert list(back["ai_score"]) == [analyze(s["text"]).score for s in samples]
    assert "text" not in back.columns and "id" in back.columns


def test_duckdb_engine_equals_python(tmp_path, samples):
    pytest.importorskip("duckdb")
    src = tmp_path / "in.parquet"
    _df(samples).to_parquet(src)
    dst = tmp_path / "out.parquet"
    score_file_duckdb(src, dst, id_col="id")
    got = pd.read_parquet(dst).set_index("doc_id")["ai_score"].to_dict()
    assert got == {s["id"]: analyze(s["text"]).score for s in samples}


def test_txt_folder(tmp_path, samples):
    d = tmp_path / "docs"
    d.mkdir()
    for s in samples:
        (d / f"{s['id']}.txt").write_text(s["text"], encoding="utf-8")
    dst = tmp_path / "out.csv"
    assert score_file(d, dst, progress=False) == len(samples)
