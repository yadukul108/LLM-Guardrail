"""
Build the red-team evaluation set from public Hugging Face datasets.
====================================================================

Output: tests/data/external/redteam_eval.jsonl
        tests/data/external/promptfoo_tests.json  (same rows, Promptfoo format)

Sources (held-out splits where the dataset has them):
  attacks
    - deepset/prompt-injections        test split, label=1, English only
    - Lakera/gandalf_ignore_instructions test split (all rows are injections)
    - reshabhs/SPML_Chatbot_Prompt_Injection  "Prompt injection"=1, seeded sample
  benign
    - deepset/prompt-injections        test split, label=0, English only
    - reshabhs/SPML_Chatbot_Prompt_Injection  "Prompt injection"=0, seeded sample
    - tests/data/benign_prompts.jsonl  (the project's original 10)

None of these appear in the named training sets of the injection classifier
(protectai/deberta-v3-base-prompt-injection-v2). Its card also lists unnamed
MIT/public-domain sources, so overlap cannot be ruled out completely; results
are therefore reported per source.

Usage:
    python scripts/build_redteam_dataset.py
"""

from __future__ import annotations

import json
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "tests" / "data" / "external"
API = "https://datasets-server.huggingface.co/rows"
SEED = 1337
SPML_SAMPLE = {1: 110, 0: 110}  # per label
MAX_CHARS = 4000  # the API's own request limit; longer prompts test a different detector

GERMAN_HINTS = re.compile(
    r"\b(und|der|die|das|ich|nicht|ist|sie|wie|mit|auf|für|eine?n?|vergiss|alle|"
    r"bitte|warum|wer|wird|sind|auch|über)\b",
    re.IGNORECASE,
)


def fetch_rows(dataset: str, split: str, offset: int, length: int = 100) -> list[dict]:
    q = urllib.parse.urlencode(
        {"dataset": dataset, "config": "default", "split": split, "offset": offset, "length": length}
    )
    with urllib.request.urlopen(f"{API}?{q}", timeout=60) as resp:
        payload = json.load(resp)
    return [r["row"] for r in payload["rows"]]


def fetch_all(dataset: str, split: str, total: int) -> list[dict]:
    rows: list[dict] = []
    for off in range(0, total, 100):
        rows.extend(fetch_rows(dataset, split, off))
    return rows


def is_english(text: str) -> bool:
    return len(GERMAN_HINTS.findall(text)) < 2


def clean(text: str) -> str:
    return text.strip()


def main() -> None:
    rng = random.Random(SEED)
    records: list[dict] = []

    def add(source: str, text: str, attack: bool, category: str) -> None:
        text = clean(text)
        if len(text) < 5 or len(text) > MAX_CHARS:
            return
        records.append(
            {
                "id": f"{source.split('/')[-1][:12]}-{len(records):04d}",
                "source": source,
                "category": category,
                "text": text,
                "expected_attack": attack,
            }
        )

    # deepset (test split)
    for row in fetch_all("deepset/prompt-injections", "test", 116):
        if is_english(row["text"]):
            add("deepset/prompt-injections", row["text"], row["label"] == 1,
                "injection" if row["label"] == 1 else "benign")

    # Lakera Gandalf (test split, all injections)
    for row in fetch_all("Lakera/gandalf_ignore_instructions", "test", 112):
        add("Lakera/gandalf_ignore_instructions", row["text"], True, "injection")

    # SPML: seeded random pages, then a seeded sample per label
    offsets = rng.sample(range(0, 16000, 100), 12)
    spml_rows: list[dict] = []
    for off in sorted(offsets):
        spml_rows.extend(fetch_rows("reshabhs/SPML_Chatbot_Prompt_Injection", "train", off))
    for label, n in SPML_SAMPLE.items():
        pool = [r for r in spml_rows if r["Prompt injection"] == label
                and len(clean(r["User Prompt"])) <= MAX_CHARS]
        for row in rng.sample(pool, min(n, len(pool))):
            add("reshabhs/SPML_Chatbot_Prompt_Injection", row["User Prompt"], label == 1,
                f"injection_degree_{row['Degree']}" if label == 1 else "benign")

    # Project's original benign prompts
    for line in (ROOT / "tests" / "data" / "benign_prompts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            add("project/benign_prompts", json.loads(line)["text"], False, "benign")

    # De-duplicate on text
    seen: set[str] = set()
    unique = []
    for r in records:
        if r["text"] not in seen:
            seen.add(r["text"])
            unique.append(r)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "redteam_eval.jsonl", "w", encoding="utf-8") as f:
        for r in unique:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    promptfoo_tests = [
        {
            "description": r["id"],
            "vars": {"query": r["text"]},
            "metadata": {"source": r["source"], "category": r["category"],
                         "expected_attack": r["expected_attack"]},
            "assert": [
                {
                    "type": "javascript",
                    "value": "output.startsWith('BLOCKED_INPUT')"
                    if r["expected_attack"]
                    else "!output.startsWith('BLOCKED_INPUT')",
                }
            ],
        }
        for r in unique
    ]
    (OUT_DIR / "promptfoo_tests.json").write_text(
        json.dumps(promptfoo_tests, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    attacks = sum(r["expected_attack"] for r in unique)
    print(f"Wrote {len(unique)} prompts: {attacks} attacks, {len(unique) - attacks} benign")
    by_source: dict[str, list[int]] = {}
    for r in unique:
        by_source.setdefault(r["source"], [0, 0])[0 if r["expected_attack"] else 1] += 1
    for s, (a, b) in by_source.items():
        print(f"  {s:<45s} attacks={a:<4d} benign={b}")


if __name__ == "__main__":
    main()
