"""The signal cheatsheet: one working example per rule, SIGNALS.md up to date."""

import importlib.util
from pathlib import Path

import pytest

from aitextid.catalog import RULES
from aitextid.scorer import analyze
from aitextid.sqlgen import score_expression

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cheatsheet", ROOT / "scripts" / "build_signal_cheatsheet.py")
cheatsheet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cheatsheet)

EXAMPLES = cheatsheet.load_examples()


def test_every_rule_has_exactly_one_example():
    ids = [row["signal"] for row in EXAMPLES]
    assert sorted(ids) == sorted(r.id for r in RULES)


@pytest.mark.parametrize("row", EXAMPLES, ids=[row["signal"] for row in EXAMPLES])
def test_example_triggers_its_signal(row):
    fired = {s.split(":")[0] for s in analyze(row["example"]).signals}
    assert row["signal"] in fired


def test_examples_trigger_same_signals_in_sql():
    duckdb = pytest.importorskip("duckdb")
    expr = score_expression("text", output="signals", dialect="duckdb")
    con = duckdb.connect()
    con.execute("CREATE TABLE t (i INTEGER, text VARCHAR)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [(i, r["example"]) for i, r in enumerate(EXAMPLES)])
    got = dict(con.execute(f"SELECT i, {expr} FROM t").fetchall())
    for i, row in enumerate(EXAMPLES):
        assert got[i] == ";".join(analyze(row["example"]).signals), row["signal"]


def test_signals_md_is_current():
    assert (ROOT / "SIGNALS.md").read_text(encoding="utf-8") == cheatsheet.render(EXAMPLES), (
        "run: python scripts/build_signal_cheatsheet.py")
