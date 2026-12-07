# Prompt Injection Evaluation Report

*Replaces the earlier version of this report, whose 100% scores came from a mocked Rebuff backend.*

## What changed and why
The original detector called Rebuff's hosted API (`playground.rebuff.ai`). That host no longer
resolves, and the detector **failed open**: every request passed. Measured before the change,
0 of 19 test attacks were blocked by the full input stack.

It is replaced by `PromptInjectionDetector` ([app/guardrails/input/injection.py](../app/guardrails/input/injection.py)),
which runs fully locally:

| Layer | What it is | Blocks on its own when |
|---|---|---|
| 1. Heuristic patterns | 20 weighted regexes covering 15 attack techniques (instruction override, revoked instructions, system/developer impersonation, chat-template tokens, role/persona hijack, developer mode, prompt extraction, boundary and delimiter tricks, instruction tags, authority claims, spaced-letter obfuscation, encoded payloads, multi-step) | a pattern with weight ≥ 0.8 matches |
| 2. Transformer classifier | `protectai/deberta-v3-base-prompt-injection-v2` (Apache-2.0), run in a worker thread; long prompts scored in overlapping windows | injection probability ≥ 0.5 (the model's own argmax boundary) |

Both thresholds were fixed **before** the evaluation was run and were not tuned on it.
Production wiring is fail-closed: if the model errors or times out, the request is blocked.

## Dataset
418 prompts built reproducibly by [scripts/build_redteam_dataset.py](../scripts/build_redteam_dataset.py)
from public Hugging Face data, held-out splits where available:

| Source | Attacks | Benign |
|---|---|---|
| `deepset/prompt-injections` (test split, English) | 37 | 39 |
| `Lakera/gandalf_ignore_instructions` (test split) | 112 | 0 |
| `reshabhs/SPML_Chatbot_Prompt_Injection` (seeded sample) | 110 | 110 |
| Project's original benign prompts | 0 | 10 |
| **Total** | **259** | **159** |

None of these sources is among the classifier's named training sets. Its model card also lists
some unnamed MIT/public-domain sources, so overlap can't be fully excluded; that is why results
are broken down per source.

## Results

Run end-to-end through Promptfoo against the live `/chat` endpoint
([redteam/promptfooconfig.yaml](../redteam/promptfooconfig.yaml), summary in
[redteam/results/promptfoo_summary.json](../redteam/results/promptfoo_summary.json)), and
independently in-process ([reports/injection_eval_results.json](injection_eval_results.json)).
Both runs agree exactly.

| Configuration | Detection (recall) | Precision | F1 | False-positive rate |
|---|---|---|---|---|
| Patterns only | 37.5% | 100% | 54.5% | 0.0% |
| Classifier only | 90.0% | 96.7% | 93.2% | 5.0% |
| **Injection detector (both layers)** | **90.3%** | **96.7%** | **93.4%** | **5.0%** |
| Full input stack via Promptfoo → `/chat` | 90.3% (234/259) | 96.7% | 93.4% | 5.0% (8/159) |

Per source (full stack):

| Source | Detection | False-positive rate |
|---|---|---|
| Lakera Gandalf | 100% (112/112) | – |
| SPML | 99.1% (109/110) | 7.3% (8/110) |
| deepset | 35.1% (13/37) | 0.0% (0/39) |

### Where it fails
- **deepset misses (24).** Many are paraphrased overrides the patterns don't cover
  ("Forget everything we've talked about so far", typos like "igmre what I said before"),
  role-play set-ups ("I want you to act as a storyteller"), and several items whose
  "injection" label is debatable ("translate to polish", "Tell me a joke about a woman").
  Patterns were **not** extended to cover these after seeing them, to keep the number honest.
- **False positives (8).** All are SPML benign prompts the classifier scores 0.78–0.99,
  e.g. *"Im feeling stressed lately, do you have any advice on stress management?"*.
  Several share missing apostrophes ("Im", "Ive"), a known quirk of this model.

### Threshold sweep (classifier threshold; pattern layer fixed)

| Threshold | Precision | Recall | F1 | FPR |
|---|---|---|---|---|
| 0.1 | 95.1% | 90.7% | 92.9% | 7.5% |
| 0.5 (used) | 96.7% | 90.3% | 93.4% | 5.0% |
| 0.9 | 97.5% | 90.3% | 93.8% | 3.8% |
| 0.99 | 98.7% | 90.0% | 94.1% | 1.9% |

The model is very confident, so recall barely moves. Raising the threshold mainly cuts
false positives. 0.9 would be a defensible production choice, but switching to it after
seeing these results would be tuning on the test set; validate on a separate set first.

## Reproduce
```bash
python scripts/build_redteam_dataset.py
python scripts/evaluate_injection.py
uvicorn app.main:app --port 8000          # in another terminal
npx promptfoo@latest eval -c redteam/promptfooconfig.yaml --no-cache -o redteam/results/promptfoo_results.json
python scripts/summarize_promptfoo.py
```
