# LLM Guardrail Pipeline

A FastAPI service that puts input and output guardrails around an LLM call, plus the
evaluation harness that measures how well they work.

```
POST /chat
   │
   ├─ Input guardrails ─────────────────────────────────────────────────────────
   │    request validation · oversized request · malformed input        (μs, CPU)
   │    prompt injection: 20 weighted patterns + DeBERTa classifier     (~100 ms)
   │    PII: Presidio (email, phone, card, IP, SSN)                     (~10 ms)
   │    unsafe topics: 7-category phrase + regex policy engine          (μs)
   │      → first block stops the pipeline (sequential or async+cancel)
   │
   ├─ LLM (mock provider; swap in a real one via LLMProvider)
   │
   └─ Output guardrails ────────────────────────────────────────────────────────
        toxicity (Detoxify) · PII (Presidio) · prompt/secret leakage
        (canaries, leak phrases, key regexes) · relevance to the prompt
```

Every request produces a privacy-safe audit record (lengths, per-detector timings, decision;
never the raw prompt or response). The pipeline is **fail-closed**: a detector that errors or
times out blocks the request.

## Measured results

| What | Result | Data | Report |
|---|---|---|---|
| Prompt-injection detection, Promptfoo → live `/chat` | **90.3% recall, 96.7% precision, 5.0% FPR** (234/259 attacks, 8/159 benign blocked) | 418 prompts from 3 public datasets | [injection_evaluation.md](reports/injection_evaluation.md) |
| Output guardrails, all 4 detectors | **77.8% recall, 96.1% precision, 3.2% FPR** | 125 labelled outputs (project-made) | [output_evaluation.md](reports/output_evaluation.md) |
| Pre-LLM latency, benign traffic | p50 ≈ 162–169 ms, p95 ≈ 254–269 ms (CPU) | 159 prompts × 3 | [latency_benchmark.md](reports/latency_benchmark.md) |
| Early exit vs running all checks, mixed traffic | P95 −13.6% (719 → 622 ms) | 418 prompts × 3 | same |

Known weak spots are documented in each report (paraphrased overrides, sarcasm/implicit
threats for toxicity, classifier false positives on some casual phrasing).

## Run it
```bash
python -m venv venv && venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_lg
uvicorn app.main:app --port 8000
```

## Test and evaluate
```bash
pytest                                        # 181 tests
python scripts/build_redteam_dataset.py      # fetch the public red-team set
python scripts/evaluate_injection.py         # in-process injection eval
python scripts/evaluate_output.py            # output guardrails, real models
python scripts/benchmark_input_latency.py    # real pre-LLM latency
npx promptfoo@latest eval -c redteam/promptfooconfig.yaml --no-cache -o redteam/results/promptfoo_results.json
python scripts/summarize_promptfoo.py
```

## Layout
```
app/
  api/            routes, dependency wiring (one shared fail-closed pipeline)
  guardrails/     input/ (deterministic, injection, unsafe_topic) · output/ · presidio.py
  orchestration/  input_pipeline (sequential / async early exit) · output_pipeline · pipeline
  evaluation/     metrics, evaluators, labelled output datasets
redteam/          Promptfoo config + results
scripts/          dataset build, evaluations, benchmarks
reports/          evaluation and benchmark write-ups
tests/
```

`app/guardrails/input/rebuff_detector.py` is kept for reference only: Rebuff's hosted API is
offline, so it is no longer wired into the pipeline.
