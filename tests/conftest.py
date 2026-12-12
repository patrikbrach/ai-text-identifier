import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def samples():
    with open(ROOT / "examples" / "samples.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


EDGE_CASES = [
    "",
    "Hi",
    "One. Two. Three.",
    "Nothing to see here.\n\n\n",
    "oaicite turn0search0 https://example.com/?utm_source=chatgpt.com As an AI language model, I can't browse the internet.",
    "## Key Benefits And Features\n- **Speed:** fast\n- **Scale:** big\n​zero width \U0001F680 rocket — dash “quote”",
    "It’s not just a tool — it’s a movement. Not only fast but also cheap.",
    "Delve delve DELVE tapestry testament pivotal. " * 30,
    "Café naïve résumé — über delve élève. Если так.",
    "Line one\nLine two\nLine three\nLine four\nLine five has many more words in it than the others do",
]
