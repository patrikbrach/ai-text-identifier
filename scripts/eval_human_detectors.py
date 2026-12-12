"""Evaluate the heuristic score on the Human Detectors corpus.

Corpus: Russell, Karpinska & Iyyer (2025), "People who frequently use ChatGPT
for writing tasks are accurate and robust detectors of AI-generated text".
300 non-fiction articles: 150 human (published), 150 AI (GPT-4o, Claude 3.5
Sonnet, o1-pro, paraphrased GPT-4o, humanized o1-pro), 30+30 per arm.

    git clone https://github.com/jenna-russell/human_detectors
    python scripts/eval_human_detectors.py human_detectors/human_detectors.json

Prompts are split dev (odd prompt_id) / test (even prompt_id). Report the test
numbers; dev is where constants were tuned.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextid.evaluation import auc, tpr_at_fpr  # noqa: E402
from aitextid.scorer import analyze  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--features", action="store_true", help="print feature medians")
    args = ap.parse_args()

    data = json.load(open(args.path, encoding="utf-8"))
    rows = []
    for v in data.values():
        pid = int(v["prompt_id"])
        split = "dev" if pid % 2 else "test"
        if args.split != "all" and split != args.split:
            continue
        a = analyze(v["article"])
        rows.append({
            "arm": v["generation_model"],
            "y": 0 if v["ground_truth"] == "Human-written" else 1,
            "score": a.score,
            "a": a,
            "split": split,
        })

    def report(name, rs):
        ys = [r["y"] for r in rs]
        ss = [r["score"] for r in rs]
        print(f"{name:22s} n={len(rs):3d}  AUC={auc(ys, ss):.3f}  "
              f"TPR@FPR<=5%={tpr_at_fpr(ys, ss, 0.05):.2f}  "
              f"human>=60: {sum(1 for r in rs if r['y']==0 and r['score']>=60)}/{ys.count(0)}  "
              f"ai>=60: {sum(1 for r in rs if r['y']==1 and r['score']>=60)}/{ys.count(1)}")

    report(f"ALL ({args.split})", rows)
    for arm in sorted({r["arm"] for r in rows}):
        report(arm, [r for r in rows if r["arm"] == arm])

    if args.features:
        keys = ["content", "vocab", "rhythm", "vocab_per_1k", "em_dash_per_1k"]
        for y, lab in ((0, "human"), (1, "ai")):
            sub = [r["a"] for r in rows if r["y"] == y]
            med = {k: round(statistics.median(a.breakdown[k] for a in sub), 2) for k in keys}
            cvs = [a.features["sentence_cv"] for a in sub if a.features["sentence_cv"] is not None]
            pcv = [a.features["paragraph_cv"] for a in sub if a.features["paragraph_cv"] is not None]
            med["sentence_cv"] = round(statistics.median(cvs), 3)
            med["paragraph_cv"] = round(statistics.median(pcv), 3)
            print(lab, med)
        # per-rule firing rates
        print("\nrule firing rate (human vs ai):")
        rule_ids = rows[0]["a"].counts.keys()
        for rid in rule_ids:
            h = sum(1 for r in rows if r["y"] == 0 and r["a"].counts[rid] > 0)
            m = sum(1 for r in rows if r["y"] == 1 and r["a"].counts[rid] > 0)
            nh = sum(1 for r in rows if r["y"] == 0)
            nm = len(rows) - nh
            print(f"  {rid:26s} human {h/nh:5.1%}   ai {m/nm:5.1%}")


if __name__ == "__main__":
    main()
