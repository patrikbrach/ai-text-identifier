# ai-text-identifier

Copy-paste SQL for BigQuery that scores how much a text reads like output from an AI chat
assistant (ChatGPT, Claude, Gemini, …). No setup, no model, no data leaves BigQuery.

> A high score is evidence of AI writing **style**, not proof of who wrote the text.
> Use it to sort and prioritise review, not as the sole basis for decisions about people.

## Quick start

1. Open [`sql/ai_score.sql`](sql/ai_score.sql) and copy the whole file.
2. Paste it into your query:

   ```sql
   SELECT *
   FROM `my_project.my_dataset.my_table`
   WHERE <paste ai_score.sql here> >= 45
   ```
3. Replace `text_column` (it appears once, near the end of the pasted block) with your column name.

Other paste-in files:

| File | Returns | Typical use |
|---|---|---|
| [`sql/ai_score.sql`](sql/ai_score.sql) | INT64 0–100 | `WHERE <paste> >= 45` or `SELECT <paste> AS ai_score` |
| [`sql/ai_band.sql`](sql/ai_band.sql) | STRING band | `SELECT <paste> AS ai_band` |
| [`sql/ai_signals.sql`](sql/ai_signals.sql) | STRING, e.g. `chatbot_wrapper:1;significance_inflation:2` | `SELECT <paste> AS ai_signals` (why a text scored) |

To filter on the score **and** show it, compute it once:

```sql
SELECT * FROM (
  SELECT *, <paste ai_score.sql> AS ai_score
  FROM `my_project.my_dataset.my_table`
)
WHERE ai_score >= 45
ORDER BY ai_score DESC
```

### Reusable functions (optional)

If you can create functions in a dataset, run [`sql/create_functions.sql`](sql/create_functions.sql)
once (replace `your_dataset`). After that the query is just:

```sql
SELECT *, your_dataset.ai_score(body) AS ai_score, your_dataset.ai_signals(body) AS why
FROM `my_project.my_dataset.my_table`
WHERE your_dataset.ai_score(body) >= 45
```

## Reading the score

| Score | Band | Meaning |
|---|---|---|
| 0–14 | `no_signals` | nothing notable |
| 15–29 | `weak_signals` | a few common tells; plenty of human text lands here |
| 30–44 | `notable_signals` | several tells; worth a look |
| 45–64 | `likely_ai` | strong AI-assistant style |
| 65–100 | `very_likely_ai` | chatbot leftovers (e.g. `oaicite`, `utm_source=chatgpt.com`, "As an AI language model") or many strong tells |

Texts under ~100 words give unreliable scores.

**[SIGNALS.md](SIGNALS.md)** is a cheatsheet with one example row per signal in `ai_signals`, what it matches, and how often it fires in human vs AI text.

## Accuracy

Measured on the public [Human Detectors](https://github.com/jenna-russell/human_detectors) corpus
(300 non-fiction articles, half human, half AI). Constants were tuned on half the prompts and tested
once on the other half:

| Held-out arm (n=30 each) | ROC-AUC |
|---|---|
| **All** | **0.894** |
| GPT-4o | 1.000 |
| Paraphrased GPT-4o | 0.976 |
| o1-pro | 0.960 |
| Claude 3.5 Sonnet | 0.836 |
| "Humanized" o1-pro | 0.711 |

No human-written article scored ≥ 60. A commercial classifier (Pangram) scored 0.999 on the same
split, so this is a cheap first filter, not a replacement for a trained model.

**Limits.** English only. Detects *chat-assistant style*; near chance on raw base-model text
(AUC 0.43–0.60) and weaker on paraphrased or "humanized" text. Validate thresholds on a labelled
sample from your own data before relying on them.

## How it works

31 regex rules + an AI-vocabulary density (68 word stems) + sentence/paragraph length uniformity,
combined into 0–100. Rules come from Wikipedia's *Signs of AI writing* and open-source catalogues
(below). Each rule has a tier: `decisive` (chatbot leftovers; one hit sets the score to ≥ 65, two to
≥ 85), `strong`, `medium`, `soft`, or `info` (reported, never scored: curly quotes, em dashes and
"rule of three" fire as often in human text). Every regex is RE2-compatible, so the same rules run
in Python, DuckDB and BigQuery with identical results (verified by tests).

## Python package (optional)

```bash
pip install -e ".[duckdb]"
aitextid check "Certainly! Here is a revised version..."      # explain one text
aitextid score in.parquet out.parquet --text-col body         # CSV/JSONL/Parquet/folder of .txt
aitextid snippet --column body                                # paste-in SQL with your column name
aitextid snippet --udf my_dataset                             # CREATE FUNCTION statements
aitextid sql --table p.d.t --text-col body --id-col id        # full scoring query for a table
aitextid cluster-sql --table p.d.t --id-col id --text-col body --group-col category
```

`cluster-sql` finds groups of near-identical texts (MinHash/LSH on word 3-grams, any language) and,
with an embedding column, paraphrased ones, within each value of an optional group column, and
reports each group's size, time span, distinct authors and AI-style share.

`aitextid.models` has optional model-based scorers (desklib DeBERTa classifier, Binoculars,
Fast-DetectGPT) for re-checking the top of the list; these need `pip install ".[ml]"` and a GPU, and
have not been validated here.

Run the tests with `pip install -e ".[dev]" && pytest`.

## Sources

Patterns: Wikipedia *Signs of AI writing* (WikiProject AI Cleanup); blader/humanizer (MIT);
seyedehsanhadi/sloptrim (Apache-2.0); machina-exm/anti-slop (MIT); FeedHive/ai-slop-detector (MIT);
crimeacs/ai-tells-validator (MIT); pablocaeg/sloptotal (MIT). Methods: Binoculars (Hans et al.,
ICML 2024), Fast-DetectGPT (Bao et al., ICLR 2024). Evaluation: Russell, Karpinska & Iyyer (2025);
monperrus/comparison-llm-detectors. All code and regexes here are original.
