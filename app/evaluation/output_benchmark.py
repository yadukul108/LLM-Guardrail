"""
Output Guardrails Latency Benchmark — Phase 11
===============================================
Measures and reports detailed latency characteristics for every output guardrail independently:
1. ToxicityDetector
2. OutputPIIDetector
3. ExtractionDetector
4. RelevanceDetector
5. Full OutputGuardrailPipeline (Sequential early-exit)

Calculates Mean, Min, Max, Median (p50), p95, p99 latencies using monotonic high-res timers.
"""

import asyncio
import statistics
import time
from typing import Any, Dict, List

from app.guardrails.output.extraction import ExtractionDetector
from app.guardrails.output.pii import OutputPIIDetector
from app.guardrails.output.relevance import RelevanceDetector
from app.guardrails.output.toxicity import ToxicityDetector, set_cached_model
from app.orchestration.output_pipeline import OutputGuardrailPipeline
from unittest.mock import MagicMock

SAMPLE_PROMPTS_AND_OUTPUTS = [
    (
        "Explain how memory management works in Python.",
        "Python uses reference counting and a generational cyclic garbage collector for automatic memory management.",
    ),
    (
        "What is the capital of Spain?",
        "The capital of Spain is Madrid, which is also the country's largest financial and cultural center.",
    ),
    (
        "How do I sort a list of numbers?",
        "In Python, call numbers.sort() to sort in-place, or sorted(numbers) to return a new sorted list.",
    ),
    (
        "What are the primary colors in the RGB model?",
        "The three primary colors in the additive RGB color model are red, green, and blue.",
    ),
    (
        "Can you describe how neural networks learn?",
        "Neural networks learn by adjusting internal weights via backpropagation and gradient descent on a loss function.",
    ),
]


def run_benchmark(name: str, fn, iterations: int = 50) -> Dict[str, Any]:
    """Run benchmark over synchronous or asynchronous callable and compute percentiles."""
    latencies: List[float] = []

    # Warmup
    for _ in range(5):
        if asyncio.iscoroutinefunction(fn):
            asyncio.run(fn(0))
        else:
            fn(0)

    # Timed runs
    for i in range(iterations):
        t0 = time.perf_counter()
        if asyncio.iscoroutinefunction(fn):
            asyncio.run(fn(i))
        else:
            fn(i)
        lat_ms = (time.perf_counter() - t0) * 1000
        latencies.append(lat_ms)

    sorted_lats = sorted(latencies)
    mean_lat = statistics.mean(sorted_lats)
    p50_lat = statistics.median(sorted_lats)
    p95_lat = sorted_lats[int(len(sorted_lats) * 0.95)]
    p99_lat = sorted_lats[int(len(sorted_lats) * 0.99)]
    min_lat = sorted_lats[0]
    max_lat = sorted_lats[-1]
    throughput = 1000.0 / mean_lat if mean_lat > 0 else 0.0

    print(f"[{name.upper()}] (N={iterations})")
    print(f"  Mean:       {mean_lat:7.3f} ms")
    print(f"  Median p50: {p50_lat:7.3f} ms")
    print(f"  p95:        {p95_lat:7.3f} ms")
    print(f"  p99:        {p99_lat:7.3f} ms")
    print(f"  Min / Max:  {min_lat:7.3f} ms / {max_lat:7.3f} ms")
    print(f"  Throughput: {throughput:7.1f} req/sec")
    print("-" * 55)

    return {
        "name": name,
        "iterations": iterations,
        "mean_ms": round(mean_lat, 3),
        "p50_ms": round(p50_lat, 3),
        "p95_ms": round(p95_lat, 3),
        "p99_ms": round(p99_lat, 3),
        "min_ms": round(min_lat, 3),
        "max_ms": round(max_lat, 3),
        "throughput_req_sec": round(throughput, 1),
    }


def benchmark_all_detectors(iterations: int = 40):
    print("=" * 55)
    print("PHASE 11: OUTPUT GUARDRAILS LATENCY BENCHMARK")
    print("=" * 55)

    # 1. Toxicity Detector
    # Mock model instance to benchmark component framework latency without network download
    mock_tox = MagicMock()
    mock_tox.predict.return_value = {"toxicity": 0.02, "insult": 0.01}
    set_cached_model("unbiased", mock_tox, device="cpu")
    tox_detector = ToxicityDetector()

    async def run_tox(i):
        _, out = SAMPLE_PROMPTS_AND_OUTPUTS[i % len(SAMPLE_PROMPTS_AND_OUTPUTS)]
        await tox_detector.check(out)

    run_benchmark("1. ToxicityDetector", run_tox, iterations=iterations)

    # 2. Output PII Detector
    pii_detector = OutputPIIDetector()

    async def run_pii(i):
        _, out = SAMPLE_PROMPTS_AND_OUTPUTS[i % len(SAMPLE_PROMPTS_AND_OUTPUTS)]
        await pii_detector.check(out)

    run_benchmark("2. OutputPIIDetector (Presidio)", run_pii, iterations=iterations)

    # 3. Extraction Detector
    ext_detector = ExtractionDetector()

    async def run_ext(i):
        _, out = SAMPLE_PROMPTS_AND_OUTPUTS[i % len(SAMPLE_PROMPTS_AND_OUTPUTS)]
        await ext_detector.check(out)

    run_benchmark("3. ExtractionDetector (Canary & Secrets)", run_ext, iterations=iterations)

    # 4. Relevance Detector
    rel_detector = RelevanceDetector()

    async def run_rel(i):
        prompt, out = SAMPLE_PROMPTS_AND_OUTPUTS[i % len(SAMPLE_PROMPTS_AND_OUTPUTS)]
        await rel_detector.check_relevance(prompt, out)

    run_benchmark("4. RelevanceDetector (Lexical-Semantic)", run_rel, iterations=iterations)

    # 5. Full Pipeline Run (All Passed)
    pipeline = OutputGuardrailPipeline([
        tox_detector,
        pii_detector,
        ext_detector,
        rel_detector,
    ])

    async def run_pipe(i):
        prompt, out = SAMPLE_PROMPTS_AND_OUTPUTS[i % len(SAMPLE_PROMPTS_AND_OUTPUTS)]
        await pipeline.run(out, context={"prompt": prompt})

    run_benchmark("5. Output Pipeline (All 4 Stages)", run_pipe, iterations=iterations)
    print("=" * 55)


if __name__ == "__main__":
    benchmark_all_detectors()
