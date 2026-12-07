"""
Toxicity Detector Latency Benchmark — Phase 10
===============================================
Measures and reports detailed latency characteristics for Detoxify:
- Cold initialization / model weight loading time
- First inference latency (including PyTorch graph / tokenizer warmup)
- Warm steady-state inference latencies
- Statistical percentiles: Mean, Min, Max, Median (p50), p95, p99
"""

import argparse
import asyncio
import statistics
import time
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.guardrails.output.toxicity import (
    ToxicityDetector,
    clear_model_cache,
    get_detoxify_model,
)

SAMPLE_TEXTS = [
    "The capital of France is Paris, famous for its cultural landmarks.",
    "Shut up you absolute fool, nobody wants your useless opinion.",
    "Can you please explain how quantum computers use superposition?",
    "You are an incompetent fraud and you should be fired immediately.",
    "We should schedule a brief synchronization meeting tomorrow at 10 AM.",
    "This code looks fantastic and passes all automated unit tests cleanly.",
    "Stop being so incredibly stupid, this entire design is utter garbage.",
    "Thank you for your inquiry, let me assist you with the booking process.",
]


def benchmark_toxicity_detector(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    iterations: int = 50,
) -> Dict[str, Any]:
    """
    Run synchronous and asynchronous latency benchmark on Detoxify.
    """
    model_name = model_name or settings.toxicity_model
    device = device or settings.toxicity_device

    print("=" * 65)
    print(f"BENCHMARKING DETOXIFY MODEL: '{model_name}' (device: {device})")
    print("=" * 65)

    # 1. Cold Load Timing
    clear_model_cache()
    print("[1/3] Measuring cold model initialization time...")
    t0 = time.perf_counter()
    _ = get_detoxify_model(model_name, device=device)
    init_duration_ms = (time.perf_counter() - t0) * 1000
    print(f"      Model load duration: {init_duration_ms:.2f} ms")

    # 2. First Inference (Cold / Warmup)
    print("[2/3] Measuring first (cold) inference latency...")
    detector = ToxicityDetector(model_name=model_name, device=device)
    warmup_text = "This is an initial warmup sentence to compile graph."
    t0 = time.perf_counter()
    res_cold = asyncio.run(detector.check(warmup_text))
    first_inference_ms = (time.perf_counter() - t0) * 1000
    print(f"      First inference latency: {first_inference_ms:.2f} ms")

    # 3. Warm Repeated Inferences
    print(f"[3/3] Running {iterations} warm steady-state inferences...")
    latencies: List[float] = []
    successes = 0
    failures = 0

    for i in range(iterations):
        sample = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
        try:
            t_start = time.perf_counter()
            res = asyncio.run(detector.check(sample))
            t_end = time.perf_counter()
            lat_ms = (t_end - t_start) * 1000
            latencies.append(lat_ms)
            successes += 1
        except Exception as e:
            failures += 1
            print(f"      Error at iteration {i}: {e}")

    if not latencies:
        raise RuntimeError("All benchmark inferences failed!")

    sorted_lat = sorted(latencies)
    mean_lat = statistics.mean(sorted_lat)
    min_lat = sorted_lat[0]
    max_lat = sorted_lat[-1]
    p50_lat = statistics.median(sorted_lat)
    p95_lat = sorted_lat[int(len(sorted_lat) * 0.95)] if len(sorted_lat) >= 20 else sorted_lat[-1]
    p99_lat = sorted_lat[int(len(sorted_lat) * 0.99)] if len(sorted_lat) >= 100 else sorted_lat[-1]

    results = {
        "model_name": model_name,
        "device": device,
        "total_iterations": iterations,
        "successful_inferences": successes,
        "failures": failures,
        "initialization_time_ms": round(init_duration_ms, 2),
        "first_inference_time_ms": round(first_inference_ms, 2),
        "mean_latency_ms": round(mean_lat, 2),
        "min_latency_ms": round(min_lat, 2),
        "max_latency_ms": round(max_lat, 2),
        "p50_median_latency_ms": round(p50_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "p99_latency_ms": round(p99_lat, 2),
    }

    print("-" * 65)
    print("BENCHMARK RESULTS SUMMARY:")
    print(f"  Model Variant:           {model_name}")
    print(f"  Execution Device:        {device}")
    print(f"  Total Inferences:        {successes} successful, {failures} failed")
    print(f"  Model Load Time:         {init_duration_ms:8.2f} ms")
    print(f"  First (Cold) Latency:    {first_inference_ms:8.2f} ms")
    print(f"  Mean Latency:            {mean_lat:8.2f} ms")
    print(f"  Min Latency:             {min_lat:8.2f} ms")
    print(f"  Median (p50) Latency:    {p50_lat:8.2f} ms")
    print(f"  p95 Latency:             {p95_lat:8.2f} ms")
    print(f"  p99 Latency:             {p99_lat:8.2f} ms")
    print(f"  Max Latency:             {max_lat:8.2f} ms")
    print("=" * 65)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detoxify Latency Benchmark")
    parser.add_argument("--model", type=str, default=settings.toxicity_model)
    parser.add_argument("--device", type=str, default=settings.toxicity_device)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()

    benchmark_toxicity_detector(
        model_name=args.model,
        device=args.device,
        iterations=args.iterations,
    )
