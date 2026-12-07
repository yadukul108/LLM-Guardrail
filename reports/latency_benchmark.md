# Pre-LLM Latency Benchmark (real detectors)

Produced by [scripts/benchmark_input_latency.py](../scripts/benchmark_input_latency.py); raw
numbers in [latency_benchmark.json](latency_benchmark.json). CPU only (Windows laptop,
Python 3.14, torch 2.15), 3 interleaved repeats over the 418-prompt red-team set.

The older [app/orchestration/early_exit_benchmark.py](../app/orchestration/early_exit_benchmark.py)
uses synthetic detectors that just `sleep()`; it tests the scheduler, not real latency.

## Configurations
- **full_validation**: all 6 detectors run on every request, sequentially (no early exit)
- **sequential_exit**: priority order, first block stops the pipeline
- **async_exit**: size checks first, then the other detectors concurrently; first block cancels the rest

## Results (final code, with the in-detector classifier short-circuit)

| Traffic | Config | p50 | p95 | p99 | mean | detectors / request |
|---|---|---|---|---|---|---|
| mixed (62% attacks) | full_validation | 164.5 ms | 719.4 ms | 1242 ms | 208.8 ms | 6.0 |
| | sequential_exit | 169.6 ms | **621.7 ms** | 1090 ms | 189.7 ms | 4.84 |
| | async_exit | 165.8 ms | 653.7 ms | 1146 ms | 192.4 ms | 5.5 |
| benign only | full_validation | 180.2 ms | 291.5 ms | 415 ms | 194.1 ms | 6.0 |
| | sequential_exit | 168.8 ms | 269.4 ms | 335 ms | 178.8 ms | 5.9 |
| | async_exit | 161.9 ms | 254.2 ms | 376 ms | 173.3 ms | 6.0 |

## What the numbers support
- **Early exit cuts mixed-traffic P95 by 13–14%** (719 → 622 ms = 13.6% here; 695 → 603 ms = 13.2% in an earlier
  full run). This is the only effect that reproduced across runs.
- **Short-circuiting the classifier** when a high-confidence pattern already blocks cut mean
  mixed-traffic latency from ~248 ms to ~209 ms for full validation between the two runs
  (−16%). Treat that as indicative: it compares separate runs, and run-to-run noise on this
  machine is 15–20% at the tail.
- **Async gives no reliable gain.** The DeBERTa classifier (~100–150 ms, more for long prompts
  scored in several windows) dominates, so running the cheap detectors alongside it saves little,
  and threads already running can't be cancelled. `/chat` uses async by default; sequential
  would be equally fine.
- **The cost of real detection.** Before this change the pre-LLM path was ~10–14 ms, because
  injection "detection" was a dead HTTP call that failed open. A real transformer is now the
  dominant cost.

## Next steps if latency matters
Export the classifier to ONNX with int8 quantisation (typically 2–4× faster on CPU), use a
smaller model, or move inference to a GPU. Each is a measurable before/after for this benchmark.
