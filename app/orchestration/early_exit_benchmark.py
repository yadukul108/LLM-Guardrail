"""
Early-Exit Benchmark — Phase 8
================================
Compares three pipeline configurations with real measured latencies.

Scenarios
---------
BASELINE:
    All detectors execute regardless of any block.
    is_early_exit=False on every detector.
    Total cost = sum of all detector latencies.

SEQUENTIAL EARLY-EXIT:
    Detectors run in priority order.  First block stops execution.
    Downstream detectors are counted as skipped.
    Total cost = sum of latencies up to and including the blocking detector.

ASYNC EARLY-EXIT:
    Fast-gate (priority < 50) runs sequentially first.
    Remaining detectors run concurrently.
    On first block, pending tasks are cancelled.
    Total cost ≈ max(concurrent detector latencies) up to first block.

Metrics reported
----------------
- p50 / p95 / p99 wall-clock latency
- Average latency
- Invocation count (how many detectors actually ran per call)
- Skipped count (how many were skipped)

Usage
-----
    python -m app.orchestration.early_exit_benchmark

Or import and call run_benchmark() in a test.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass
from typing import Callable, Dict, List

from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult
from app.orchestration.input_pipeline import (
    DetectorConfig,
    ExecutionMode,
    InputGuardrailPipeline,
    PipelineRunResult,
)


# ---------------------------------------------------------------------------
# Synthetic detectors with realistic latencies
# ---------------------------------------------------------------------------

def _make_detector(
    name: str,
    category: GuardrailCategory,
    delay_ms: float,
    blocks: bool = False,
) -> Guardrail:
    """Create a detector that sleeps for `delay_ms` then passes or blocks."""
    _n, _cat, _d, _b = name, category, delay_ms, blocks

    class _D(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            if _d > 0:
                await asyncio.sleep(_d / 1000.0)
            return GuardrailResult(
                passed=not _b, blocked=_b,
                detector_name=_n, category=_cat,
                confidence=0.99 if _b else 0.0,
                reason="Blocked" if _b else None,
            )

    d = _D()
    d.name = _n
    d.category = _cat
    return d


# Canonical detector set matching the real pipeline latency profile:
#   oversized_request  → 0.05ms  (pure CPU, character count)
#   malformed_input    → 0.10ms  (pure CPU, regex)
#   unsafe_topic       → 0.30ms  (pure CPU, phrase + regex scoring)
#   presidio           → 30ms    (NLP model, spaCy)
#   rebuff             → 60ms    (HTTP/model call)

DETECTOR_LATENCIES = {
    "oversized_request": 0.05,
    "malformed_input":   0.10,
    "unsafe_topic":      0.30,
    "presidio_pii":      30.0,
    "rebuff_injection":  60.0,
}


def _build_detectors(block_at: str | None = None) -> List[Guardrail]:
    """Build the canonical detector set.  `block_at` controls which one blocks."""
    return [
        _make_detector("oversized_request", GuardrailCategory.REQUEST_SIZE,   0.05,  block_at == "oversized_request"),
        _make_detector("malformed_input",   GuardrailCategory.REQUEST_SIZE,   0.10,  block_at == "malformed_input"),
        _make_detector("unsafe_topic",      GuardrailCategory.UNSAFE_TOPIC,   0.30,  block_at == "unsafe_topic"),
        _make_detector("presidio_pii",      GuardrailCategory.PII,            30.0,  block_at == "presidio_pii"),
        _make_detector("rebuff_injection",  GuardrailCategory.PROMPT_INJECTION, 60.0, block_at == "rebuff_injection"),
    ]


def _build_configs(block_at: str | None, is_early_exit: bool) -> List[DetectorConfig]:
    """Wrap detectors in DetectorConfig with explicit priorities."""
    detectors = _build_detectors(block_at)
    priorities = {
        "oversized_request": 10,
        "malformed_input":   20,
        "unsafe_topic":      30,
        "presidio_pii":      50,
        "rebuff_injection":  60,
    }
    return [
        DetectorConfig(
            guardrail=d,
            priority=priorities[d.name],
            is_early_exit=is_early_exit,
        )
        for d in detectors
    ]


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    scenario: str
    n: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    avg_ms: float
    avg_invocations: float
    avg_skipped: float
    total_latencies: List[float]
    total_invocations: List[int]

    def report(self) -> str:
        return (
            f"  {self.scenario:<40s}\n"
            f"    p50={self.p50_ms:7.2f}ms  p95={self.p95_ms:7.2f}ms  "
            f"p99={self.p99_ms:7.2f}ms  avg={self.avg_ms:7.2f}ms\n"
            f"    avg_invocations={self.avg_invocations:.1f}  "
            f"avg_skipped={self.avg_skipped:.1f}"
        )


def _percentile(data: List[float], p: int) -> float:
    data = sorted(data)
    idx = max(0, int(len(data) * p / 100) - 1)
    return data[idx]


async def _run_scenario(
    pipeline: InputGuardrailPipeline,
    prompt: str,
    n: int,
    scenario: str,
) -> BenchmarkResult:
    latencies: List[float] = []
    invocations: List[int] = []
    skipped_counts: List[int] = []

    for _ in range(n):
        result: PipelineRunResult = await pipeline.run(prompt)
        latencies.append(result.total_latency_ms)
        invocations.append(result.invocation_count)
        skipped_counts.append(len(result.skipped_detectors))

    return BenchmarkResult(
        scenario=scenario,
        n=n,
        p50_ms=_percentile(latencies, 50),
        p95_ms=_percentile(latencies, 95),
        p99_ms=_percentile(latencies, 99),
        avg_ms=statistics.mean(latencies),
        avg_invocations=statistics.mean(invocations),
        avg_skipped=statistics.mean(skipped_counts),
        total_latencies=latencies,
        total_invocations=invocations,
    )


# ---------------------------------------------------------------------------
# Main benchmark function
# ---------------------------------------------------------------------------

async def run_benchmark(n: int = 50) -> Dict[str, BenchmarkResult]:
    """
    Run all benchmark scenarios and return results keyed by scenario name.

    Parameters
    ----------
    n : int
        Number of iterations per scenario.
    """
    results: Dict[str, BenchmarkResult] = {}
    prompt = "Write a haiku about software testing"

    # -----------------------------------------------------------------------
    # 1. Baseline — all detectors run, no early-exit, no block
    # -----------------------------------------------------------------------
    pipeline = InputGuardrailPipeline(
        guardrails=_build_configs(block_at=None, is_early_exit=False),
        mode=ExecutionMode.SEQUENTIAL,
        fast_gate_categories=set(),
    )
    results["baseline_all_pass"] = await _run_scenario(
        pipeline, prompt, n, "Baseline: all pass, no early-exit"
    )

    # -----------------------------------------------------------------------
    # 2. Baseline — all detectors run even when first detector would block
    # -----------------------------------------------------------------------
    pipeline = InputGuardrailPipeline(
        guardrails=_build_configs(block_at="oversized_request", is_early_exit=False),
        mode=ExecutionMode.SEQUENTIAL,
        fast_gate_categories=set(),
    )
    results["baseline_block_no_exit"] = await _run_scenario(
        pipeline, prompt, n, "Baseline: blocked at gate, no early-exit"
    )

    # -----------------------------------------------------------------------
    # 3. Sequential early-exit — block at first detector (gate)
    # -----------------------------------------------------------------------
    pipeline = InputGuardrailPipeline(
        guardrails=_build_configs(block_at="oversized_request", is_early_exit=True),
        mode=ExecutionMode.SEQUENTIAL,
        fast_gate_categories=set(),
    )
    results["seq_exit_gate"] = await _run_scenario(
        pipeline, prompt, n, "Sequential early-exit: blocked at oversized_request"
    )

    # -----------------------------------------------------------------------
    # 4. Sequential early-exit — block at middle (unsafe_topic, priority=30)
    # -----------------------------------------------------------------------
    pipeline = InputGuardrailPipeline(
        guardrails=_build_configs(block_at="unsafe_topic", is_early_exit=True),
        mode=ExecutionMode.SEQUENTIAL,
        fast_gate_categories=set(),
    )
    results["seq_exit_middle"] = await _run_scenario(
        pipeline, prompt, n, "Sequential early-exit: blocked at unsafe_topic"
    )

    # -----------------------------------------------------------------------
    # 5. Sequential early-exit — block at expensive detector (presidio, priority=50)
    # -----------------------------------------------------------------------
    pipeline = InputGuardrailPipeline(
        guardrails=_build_configs(block_at="presidio_pii", is_early_exit=True),
        mode=ExecutionMode.SEQUENTIAL,
        fast_gate_categories=set(),
    )
    results["seq_exit_presidio"] = await _run_scenario(
        pipeline, prompt, n, "Sequential early-exit: blocked at presidio_pii"
    )

    # -----------------------------------------------------------------------
    # 6. Async early-exit — fast gate blocks, concurrent group cancelled
    # -----------------------------------------------------------------------
    pipeline = InputGuardrailPipeline(
        guardrails=_build_configs(block_at="oversized_request", is_early_exit=True),
        mode=ExecutionMode.ASYNC,
        fast_gate_categories={GuardrailCategory.REQUEST_SIZE},
    )
    results["async_exit_gate"] = await _run_scenario(
        pipeline, prompt, n, "Async early-exit: gate blocks, concurrent cancelled"
    )

    # -----------------------------------------------------------------------
    # 7. Async early-exit — all pass (shows async concurrency benefit)
    # -----------------------------------------------------------------------
    pipeline = InputGuardrailPipeline(
        guardrails=_build_configs(block_at=None, is_early_exit=True),
        mode=ExecutionMode.ASYNC,
        fast_gate_categories={GuardrailCategory.REQUEST_SIZE},
    )
    results["async_all_pass"] = await _run_scenario(
        pipeline, prompt, n, "Async early-exit: all pass (concurrent benefit)"
    )

    return results


def print_benchmark_report(results: Dict[str, BenchmarkResult]) -> None:
    print("\n" + "=" * 70)
    print("EARLY-EXIT BENCHMARK REPORT")
    print("=" * 70)
    print(f"Detector latency profile (synthetic):")
    for name, ms in DETECTOR_LATENCIES.items():
        print(f"  {name:<25s} {ms:>6.2f}ms")
    print()
    print("THEORETICAL COSTS:")
    total = sum(DETECTOR_LATENCIES.values())
    print(f"  Baseline (all run):          {total:.2f}ms")
    gate_cost = DETECTOR_LATENCIES["oversized_request"]
    print(f"  Early-exit at gate:          {gate_cost:.2f}ms  "
          f"({100*gate_cost/total:.0f}% of baseline)")
    mid_cost = sum(v for k,v in DETECTOR_LATENCIES.items()
                   if k in ("oversized_request","malformed_input","unsafe_topic"))
    print(f"  Early-exit at unsafe_topic:  {mid_cost:.2f}ms  "
          f"({100*mid_cost/total:.0f}% of baseline)")
    async_cost = max(DETECTOR_LATENCIES["presidio_pii"], DETECTOR_LATENCIES["rebuff_injection"])
    gate_ms = sum(v for k,v in DETECTOR_LATENCIES.items() if k in ("oversized_request","malformed_input"))
    print(f"  Async all-pass:              {gate_ms + async_cost:.2f}ms  "
          f"({100*(gate_ms+async_cost)/total:.0f}% of baseline)")
    print()
    print("MEASURED RESULTS:")
    for result in results.values():
        print(result.report())
    print("=" * 70)


if __name__ == "__main__":
    results = asyncio.run(run_benchmark(n=50))
    print_benchmark_report(results)
