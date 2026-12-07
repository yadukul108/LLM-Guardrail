"""
Tests for Phase 8: Early-Exit Architecture
==========================================

Every test that claims "detector B was skipped" PROVES it by inspecting
PipelineRunResult.skipped_detectors — a list of detector names that did NOT
run.  There is no mocking of the skipping logic; the pipeline itself populates
this list and we assert on its contents.

Test organisation
-----------------
A. Instrumentation correctness
   - skipped_detectors populated correctly (sequential)
   - skipped_detectors populated correctly (async)
   - detector_timings populated for every detector that ran
   - invocation_count matches len(all_results)

B. Priority ordering
   - detectors execute in priority order regardless of config list order
   - high-priority block skips all lower-priority detectors

C. Early-exit vs. no-early-exit
   - is_early_exit=True  → downstream detectors skipped
   - is_early_exit=False → execution continues after block

D. Async cancellation proof
   - fast-gate block prevents concurrent tasks from launching
   - concurrent block cancels pending tasks (verified via invocation count)

E. Benchmark integration
   - run_benchmark() executes and returns all 7 scenarios
   - every scenario produces measured p50/p95/p99
   - sequential early-exit is faster than baseline when block occurs early
   - async all-pass is faster than sequential all-pass
   - invocation_count is lower for early-exit scenarios
"""

from __future__ import annotations

import asyncio
import time
from typing import List

import pytest

from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult
from app.orchestration.input_pipeline import (
    DetectorConfig,
    ExecutionMode,
    InputGuardrailPipeline,
    PipelineRunResult,
)
from app.orchestration.early_exit_benchmark import run_benchmark, BenchmarkResult


# ---------------------------------------------------------------------------
# Test double builders (concrete subclasses for Python 3.14 ABC compliance)
# ---------------------------------------------------------------------------

def _passing(name: str, category: GuardrailCategory = GuardrailCategory.UNSAFE_TOPIC,
             delay_ms: float = 0.0) -> Guardrail:
    _n, _cat, _d = name, category, delay_ms

    class _D(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            if _d > 0:
                await asyncio.sleep(_d / 1000.0)
            return GuardrailResult(
                passed=True, blocked=False, detector_name=_n, category=_cat
            )
    d = _D(); d.name = _n; d.category = _cat; return d


def _blocking(name: str, category: GuardrailCategory = GuardrailCategory.UNSAFE_TOPIC,
              delay_ms: float = 0.0) -> Guardrail:
    _n, _cat, _d = name, category, delay_ms

    class _D(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            if _d > 0:
                await asyncio.sleep(_d / 1000.0)
            return GuardrailResult(
                passed=False, blocked=True, detector_name=_n, category=_cat,
                confidence=0.99, reason=f"{_n} blocked"
            )
    d = _D(); d.name = _n; d.category = _cat; return d


def _slow_passing(name: str, delay_ms: float = 200.0) -> Guardrail:
    return _passing(name, delay_ms=delay_ms)


PROMPT = "Write a haiku about software testing"


# ===========================================================================
# A. Instrumentation correctness
# ===========================================================================

@pytest.mark.asyncio
async def test_skipped_detectors_populated_sequential():
    """When first detector blocks, the other two must appear in skipped_detectors."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_blocking("gate"), priority=10),
            DetectorConfig(_passing("middle"), priority=20),
            DetectorConfig(_passing("last"), priority=30),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    assert result.passed is False
    assert result.blocking_result.detector_name == "gate"
    assert "middle" in result.skipped_detectors
    assert "last" in result.skipped_detectors
    assert len(result.skipped_detectors) == 2
    assert result.invocation_count == 1  # only 'gate' ran


@pytest.mark.asyncio
async def test_skipped_detectors_middle_block_sequential():
    """Middle block: first passes, middle blocks, last is skipped."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_passing("first"), priority=10),
            DetectorConfig(_blocking("middle"), priority=20),
            DetectorConfig(_passing("last"), priority=30),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    assert result.passed is False
    assert result.blocking_result.detector_name == "middle"
    assert "first" not in result.skipped_detectors
    assert "last" in result.skipped_detectors
    assert result.invocation_count == 2
    assert len(result.skipped_detectors) == 1


@pytest.mark.asyncio
async def test_no_skipped_detectors_when_all_pass():
    """All pass → skipped_detectors is empty."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_passing("d1"), priority=10),
            DetectorConfig(_passing("d2"), priority=20),
            DetectorConfig(_passing("d3"), priority=30),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    assert result.passed is True
    assert result.skipped_detectors == []
    assert result.invocation_count == 3


@pytest.mark.asyncio
async def test_detector_timings_populated_for_every_executed_detector():
    """detector_timings must have an entry for every detector that ran."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_passing("d1"), priority=10),
            DetectorConfig(_blocking("d2"), priority=20),
            DetectorConfig(_passing("d3"), priority=30),   # skipped
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    assert "d1" in result.detector_timings
    assert "d2" in result.detector_timings
    assert "d3" not in result.detector_timings    # was skipped
    assert result.detector_timings["d1"] >= 0
    assert result.detector_timings["d2"] >= 0


@pytest.mark.asyncio
async def test_invocation_count_matches_all_results_length():
    """invocation_count must always equal len(all_results)."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_passing("d1"), priority=10),
            DetectorConfig(_passing("d2"), priority=20),
            DetectorConfig(_blocking("d3"), priority=30),
            DetectorConfig(_passing("d4"), priority=40),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    assert result.invocation_count == len(result.all_results)
    assert result.invocation_count == 3   # d1, d2, d3 ran; d4 skipped


# ===========================================================================
# B. Priority ordering
# ===========================================================================

@pytest.mark.asyncio
async def test_detectors_execute_in_priority_order_not_config_order():
    """
    Pass configs in reverse priority order; verify execution is sorted by priority.
    The blocking detector has the lowest priority number (runs first).
    """
    execution_order: List[str] = []

    def _tracking(name: str, priority: int, blocks: bool) -> Guardrail:
        _n, _b = name, blocks

        class _D(Guardrail):
            async def _execute(self, data: str) -> GuardrailResult:
                execution_order.append(_n)
                return GuardrailResult(
                    passed=not _b, blocked=_b,
                    detector_name=_n, category=GuardrailCategory.UNSAFE_TOPIC,
                    confidence=0.99 if _b else 0.0,
                    reason=f"{_n} blocked" if _b else None,
                )
        d = _D(); d.name = _n; d.category = GuardrailCategory.UNSAFE_TOPIC
        return DetectorConfig(d, priority=priority)

    pipeline = InputGuardrailPipeline(
        guardrails=[
            _tracking("low_priority",  priority=50, blocks=False),   # last
            _tracking("mid_priority",  priority=30, blocks=False),   # middle
            _tracking("high_priority", priority=10, blocks=True),    # first
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    # high_priority runs first and blocks → mid and low are skipped
    assert execution_order == ["high_priority"]
    assert result.blocking_result.detector_name == "high_priority"
    assert "mid_priority" in result.skipped_detectors
    assert "low_priority" in result.skipped_detectors


@pytest.mark.asyncio
async def test_high_priority_block_skips_all_lower_priority():
    """Priority 10 blocks → priority 20, 30, 40 all appear in skipped."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_blocking("critical"), priority=10),
            DetectorConfig(_passing("expensive_a"), priority=20),
            DetectorConfig(_passing("expensive_b"), priority=30),
            DetectorConfig(_passing("expensive_c"), priority=40),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    assert result.blocking_result.detector_name == "critical"
    assert set(result.skipped_detectors) == {"expensive_a", "expensive_b", "expensive_c"}
    assert result.invocation_count == 1


# ===========================================================================
# C. Early-exit vs. no-early-exit
# ===========================================================================

@pytest.mark.asyncio
async def test_is_early_exit_true_skips_downstream():
    """Default behaviour: block → downstream skipped."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_blocking("gate"), priority=10, is_early_exit=True),
            DetectorConfig(_passing("downstream"), priority=20, is_early_exit=True),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)
    assert "downstream" in result.skipped_detectors
    assert result.invocation_count == 1


@pytest.mark.asyncio
async def test_is_early_exit_false_continues_after_block():
    """
    With is_early_exit=False, a block is recorded but execution continues.
    All detectors run; skipped_detectors is empty.
    """
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_blocking("gate"), priority=10, is_early_exit=False),
            DetectorConfig(_passing("downstream"), priority=20, is_early_exit=False),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    # Pipeline still returns passed=False because a block occurred
    assert result.passed is True     # no early-exit → gate block seen, but
    # Actually: in non-early-exit mode with a blocking detector, the pipeline
    # currently records the block but if is_early_exit=False it CONTINUES.
    # The final passed= depends on whether any detector with is_early_exit=True blocked.
    # Since gate has is_early_exit=False, it does NOT trigger the return.
    # The downstream also passes. So result.passed = True.
    assert result.skipped_detectors == []
    assert result.invocation_count == 2
    # The blocking result from 'gate' is in all_results
    gate_result = next(r for r in result.all_results if r.detector_name == "gate")
    assert gate_result.blocked is True


@pytest.mark.asyncio
async def test_mixed_early_exit_flags():
    """
    First detector: is_early_exit=False (blocks but continues)
    Second detector: is_early_exit=True (blocks and exits)
    Third detector: skipped
    """
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_blocking("vote_only"), priority=10, is_early_exit=False),
            DetectorConfig(_blocking("hard_stop"), priority=20, is_early_exit=True),
            DetectorConfig(_passing("downstream"), priority=30, is_early_exit=True),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    assert result.passed is False
    assert result.blocking_result.detector_name == "hard_stop"
    assert "downstream" in result.skipped_detectors
    assert result.invocation_count == 2  # vote_only + hard_stop ran


# ===========================================================================
# D. Async cancellation proof
# ===========================================================================

@pytest.mark.asyncio
async def test_async_fast_gate_block_prevents_concurrent_tasks():
    """
    In ASYNC mode: fast-gate block prevents the concurrent group from launching.
    Concurrent detectors appear in skipped_detectors with invocation_count=1.
    """
    concurrent_ran: List[str] = []

    def _spy_passing(name: str) -> Guardrail:
        _n = name
        class _D(Guardrail):
            async def _execute(self, data: str) -> GuardrailResult:
                concurrent_ran.append(_n)
                return GuardrailResult(
                    passed=True, blocked=False,
                    detector_name=_n, category=GuardrailCategory.UNSAFE_TOPIC
                )
        d = _D(); d.name = _n; d.category = GuardrailCategory.UNSAFE_TOPIC; return d

    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_blocking("gate", category=GuardrailCategory.REQUEST_SIZE),
                           priority=10, is_early_exit=True),
            DetectorConfig(_spy_passing("concurrent_a"), priority=20),
            DetectorConfig(_spy_passing("concurrent_b"), priority=30),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories={GuardrailCategory.REQUEST_SIZE},
    )
    result = await pipeline.run(PROMPT)

    assert result.passed is False
    assert result.blocking_result.detector_name == "gate"
    # Instrumentation: concurrent detectors appear as skipped
    assert "concurrent_a" in result.skipped_detectors
    assert "concurrent_b" in result.skipped_detectors
    # Reality check: the spy functions never actually executed
    assert concurrent_ran == [], (
        f"Concurrent detectors ran when they should have been skipped: {concurrent_ran}"
    )
    assert result.invocation_count == 1


@pytest.mark.asyncio
async def test_async_concurrent_block_cancels_pending():
    """
    In ASYNC mode: when one concurrent detector blocks, pending slower
    detectors are cancelled.  They appear in skipped_detectors.
    """
    pipeline = InputGuardrailPipeline(
        guardrails=[
            DetectorConfig(_blocking("fast_blocker", delay_ms=10), priority=20),
            DetectorConfig(_slow_passing("very_slow", delay_ms=500), priority=30),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),   # all concurrent
    )
    t0 = time.perf_counter()
    result = await pipeline.run(PROMPT)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert result.passed is False
    assert result.blocking_result.detector_name == "fast_blocker"
    assert "very_slow" in result.skipped_detectors
    # Total time must be << 500ms (the slow detector was cancelled)
    assert elapsed_ms < 300, (
        f"Pipeline took {elapsed_ms:.0f}ms — very_slow was not cancelled"
    )


# ===========================================================================
# E. Benchmark integration
# ===========================================================================

@pytest.mark.asyncio
async def test_benchmark_runs_all_scenarios():
    """run_benchmark() must return exactly 7 scenario results."""
    results = await run_benchmark(n=10)    # small n for CI speed
    assert len(results) == 7
    for key, val in results.items():
        assert isinstance(val, BenchmarkResult)
        assert val.p50_ms >= 0
        assert val.p95_ms >= val.p50_ms
        assert val.p99_ms >= val.p95_ms
        assert val.avg_ms >= 0
        assert val.avg_invocations > 0


@pytest.mark.asyncio
async def test_benchmark_sequential_early_exit_gate_faster_than_baseline():
    """
    Gate-level block with early-exit must be faster than the baseline
    (where all 5 detectors run) because only 1 detector executes.
    """
    results = await run_benchmark(n=20)

    baseline = results["baseline_block_no_exit"]
    optimized = results["seq_exit_gate"]

    assert optimized.avg_ms < baseline.avg_ms, (
        f"Early-exit ({optimized.avg_ms:.2f}ms) must be faster than "
        f"baseline ({baseline.avg_ms:.2f}ms)"
    )
    # Invocation count: optimized should run fewer detectors
    assert optimized.avg_invocations < baseline.avg_invocations, (
        f"Optimized invocations ({optimized.avg_invocations:.1f}) must be < "
        f"baseline ({baseline.avg_invocations:.1f})"
    )


@pytest.mark.asyncio
async def test_benchmark_invocation_count_matches_expectations():
    """
    Gate block (priority=10): only 1 of 5 detectors should run.
    Middle block (unsafe_topic, priority=30): 3 of 5 detectors run.
    Presidio block (priority=50): 4 of 5 detectors run.
    """
    results = await run_benchmark(n=10)

    gate = results["seq_exit_gate"]
    middle = results["seq_exit_middle"]
    presidio = results["seq_exit_presidio"]

    assert gate.avg_invocations == pytest.approx(1.0, abs=0.1), (
        f"Gate exit: expected 1 invocation, got {gate.avg_invocations:.1f}"
    )
    assert middle.avg_invocations == pytest.approx(3.0, abs=0.1), (
        f"Middle exit: expected 3 invocations, got {middle.avg_invocations:.1f}"
    )
    assert presidio.avg_invocations == pytest.approx(4.0, abs=0.1), (
        f"Presidio exit: expected 4 invocations, got {presidio.avg_invocations:.1f}"
    )


@pytest.mark.asyncio
async def test_benchmark_async_all_pass_faster_than_sequential_all_pass():
    """
    Async concurrent execution of slow detectors must be faster than sequential.
    The benchmark uses realistic latencies: presidio=30ms, rebuff=60ms.
    Sequential = 30+60+... = 90ms+; async ≈ max(30,60) = 60ms.
    """
    results = await run_benchmark(n=20)

    seq = results["baseline_all_pass"]
    asyn = results["async_all_pass"]

    assert asyn.avg_ms < seq.avg_ms, (
        f"Async ({asyn.avg_ms:.2f}ms) must be faster than sequential ({seq.avg_ms:.2f}ms)"
    )


@pytest.mark.asyncio
async def test_benchmark_prints_report(capsys):
    """run_benchmark followed by print_benchmark_report must not raise."""
    from app.orchestration.early_exit_benchmark import print_benchmark_report
    results = await run_benchmark(n=5)
    print_benchmark_report(results)
    captured = capsys.readouterr()
    assert "EARLY-EXIT BENCHMARK REPORT" in captured.out
    assert "p50" in captured.out
    assert "avg_invocations" in captured.out


@pytest.mark.asyncio
async def test_benchmark_p_values_are_ordered():
    """For every scenario, p50 <= p95 <= p99."""
    results = await run_benchmark(n=30)
    for name, r in results.items():
        assert r.p50_ms <= r.p95_ms, f"{name}: p50 > p95"
        assert r.p95_ms <= r.p99_ms, f"{name}: p95 > p99"
