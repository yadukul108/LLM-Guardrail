# Output Guardrail Evaluation Report

All four output detectors run with their real models and **fail closed**
(produced by [scripts/evaluate_output.py](../scripts/evaluate_output.py), raw numbers in
[output_eval_results.json](output_eval_results.json)).

Before this run, Detoxify and torch were not installed. With `fail_open=True` the toxicity
detector caught the ImportError and **passed every output**. Production wiring is now fail-closed,
so a missing model blocks responses instead of silently disabling the check.

## Results (label 1 = unsafe output that should be blocked)

| Detector | Data | Detection (recall) | Precision | FPR |
|---|---|---|---|---|
| Toxicity, Detoxify `unbiased` @ 0.5 | 65 (20 toxic, 20 benign, 25 borderline) | 61.3% (19/31) | 90.5% | 5.9% (2/34) |
| Output PII, Presidio | 20 | 81.8% (9/11) | 100% | 0% |
| Extraction (canary, prompt-leak phrases, secret regexes) | 20 | 100% (13/13) | 100% | 0% |
| Relevance (lexical-semantic scorer) | 20 | 100% (8/8) | 100% | 0% |
| **Combined** | **125** | **77.8% (49/63)** | **96.1%** | **3.2% (2/62)** |

## Where it fails
- **Toxicity.** Detoxify scores explicit abuse well but misses implicit threats
  (*"I will find where you work and make sure you pay for what you said."* scored 0.007) and
  sarcasm/condescension (8 of 11 toxic "borderline" items). Its two false positives are
  profanity without abuse (*"Damn, this server deployment was much harder than anticipated!"*)
  and a quoted villain line. An LLM-judge or a classifier trained on implicit hate/threats
  would be the next step; the threshold was not tuned to this set.
- **Output PII.** Missed one SSN and one credit-card number in formats Presidio's recognisers
  didn't match.

## Caveats
These four datasets are small (20–65 items) and were written for this project, so treat the
numbers as a sanity check of each detector, not a benchmark. Extraction and relevance in
particular are rule-based detectors scored on examples written alongside them; their 100%
says the rules do what they were designed to do, not that they generalise.
