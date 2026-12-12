"""Score the paired human / base-model texts shipped with ahans30/Binoculars.

    git clone https://github.com/ahans30/Binoculars
    python scripts/eval_binoculars_datasets.py Binoculars/datasets/core

These AI texts are *base-model continuations* (Falcon-7B, Llama-2-13B without
chat tuning). They contain none of the chat-assistant style the heuristic
looks for, so expect near-chance AUC: this script documents that limit.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextid.evaluation import auc  # noqa: E402
from aitextid.scorer import analyze  # noqa: E402

HUMAN_KEYS = ("article", "abstract", "text")


def main(root: str, n: int = 300) -> None:
    for path in sorted(Path(root).rglob("*.jsonl")):
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        gen_key = next(k for k in rows[0] if "generated" in k)
        hum_key = next(k for k in HUMAN_KEYS if k in rows[0])
        random.Random(0).shuffle(rows)
        ys, ss = [], []
        for r in rows[:n]:
            ys += [0, 1]
            ss += [analyze(r[hum_key]).score, analyze(r[gen_key]).score]
        print(f"{path.parent.name}/{path.name:28s} pairs={len(ys)//2:4d}  AUC={auc(ys, ss):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
