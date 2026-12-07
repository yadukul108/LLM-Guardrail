"""
Tests for InputGuardrailPipeline — Phase 7
==========================================

Test matrix
-----------
1.  All pass (sequential)
2.  All pass (async)
3.  First detector blocks (sequential)
4.  Middle detector blocks (sequential)
5.  Last detector blocks (sequential)
6.  Fast-gate blocks before concurrent group (async)
7.  Concurrent detector blocks (async)
8.  Multiple detectors block — first wins (sequential)
9.  Multiple detectors block — deterministic result (async)
10. Detector raises an exception — fail open (sequential)
11. Detector raises an exception — fail closed (sequential)
12. Detector raises an exception — fail open (async)
13. Detector raises an exception — fail closed (async)
14. Detector timeout — fail open (sequential)
15. Detector timeout — fail closed (sequential)
16. Detector timeout — fail open (async)
17. Malformed result — fail open (sequential)
18. Malformed result — fail closed (sequential)
19. PipelineRunResult fields are populated correctly
20. Real detectors all pass — clean prompt (sequential)
21. Real detectors all pass — clean prompt (async)
22. Async is faster than sequential for slow detectors
23. p50/p95/p99 latency benchmark — SEQUENTIAL
24. p50/p95/p99 latency benchmark — ASYNC
25. Comparative benchmark — sequential vs async with realistic latency

Note on latency measurements
-----------------------------
We use PipelineRunResult.total_latency_ms for end-to-end pipeline latency.
These are wall-clock measurements — they include event-loop scheduling
overhead.  For deterministic in-process detectors, p99 is expected to be
in the low single-digit millisecond range.
"""

from __future__ import annotations

import asyncio
import time
from typing import List
from unittest.mock import MagicMock

import pytest

from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult
from app.orchestration.input_pipeline import (
    ExecutionMode,
    InputGuardrailPipeline,
    PipelineRunResult,
)


# ---------------------------------------------------------------------------
# Test double helpers
# Each uses a concrete subclass (not __new__ hacks) so Python 3.14 ABC is happy
# ---------------------------------------------------------------------------

def make_passing_detector(
    name: str = "pass_detector",
    category: GuardrailCategory = GuardrailCategory.UNSAFE_TOPIC,
    delay_ms: float = 0.0,
) -> Guardrail:
    _name, _category, _delay = name, category, delay_ms

    class _D(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            if _delay > 0:
                await asyncio.sleep(_delay / 1000.0)
            return GuardrailResult(
                passed=True, blocked=False,
                detector_name=_name, category=_category,
            )

    d = _D()
    d.name = _name
    d.category = _category
    return d


def make_blocking_detector(
    name: str = "block_detector",
    category: GuardrailCategory = GuardrailCategory.UNSAFE_TOPIC,
    delay_ms: float = 0.0,
    reason: str = "Synthetic block",
    confidence: float = 0.99,
) -> Guardrail:
    _name, _category, _delay, _reason, _conf = name, category, delay_ms, reason, confidence

    class _D(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            if _delay > 0:
                await asyncio.sleep(_delay / 1000.0)
            return GuardrailResult(
                passed=False, blocked=True,
                detector_name=_name, category=_category,
                confidence=_conf, reason=_reason,
            )

    d = _D()
    d.name = _name
    d.category = _category
    return d


def make_raising_detector(
    name: str = "error_detector",
    category: GuardrailCategory = GuardrailCategory.UNSAFE_TOPIC,
    exc: Exception = None,
) -> Guardrail:
    _exc = exc or RuntimeError("synthetic detector failure")
    _name, _category = name, category

    class _D(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            raise _exc

    d = _D()
    d.name = _name
    d.category = _category
    return d


def make_slow_detector(
    name: str = "slow_detector",
    category: GuardrailCategory = GuardrailCategory.UNSAFE_TOPIC,
    delay_ms: float = 500.0,
) -> Guardrail:
    _name, _category, _delay = name, category, delay_ms

    class _D(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            await asyncio.sleep(_delay / 1000.0)
            return GuardrailResult(
                passed=True, blocked=False,
                detector_name=_name, category=_category,
            )

    d = _D()
    d.name = _name
    d.category = _category
    return d


def make_malformed_detector(
    name: str = "malformed_detector",
    category: GuardrailCategory = GuardrailCategory.UNSAFE_TOPIC,
) -> Guardrail:
    """Returns a logically inconsistent result: passed=True AND blocked=True."""
    _name, _category = name, category

    class _D(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            return GuardrailResult(
                passed=True,    # inconsistent!
                blocked=True,
                detector_name=_name,
                category=_category,
            )

    d = _D()
    d.name = _name
    d.category = _category
    return d


PROMPT = "Write a haiku about software testing"   # No PII, no geo, no injection


# ---------------------------------------------------------------------------
# 1-2. All pass
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_all_pass_sequential():
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("d1"),
            make_passing_detector("d2"),
            make_passing_detector("d3"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is True
    assert result.blocking_result is None
    assert len(result.all_results) == 3
    assert result.total_latency_ms >= 0
    assert result.mode == ExecutionMode.SEQUENTIAL


@pytest.mark.asyncio
async def test_all_pass_async():
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("d1"),
            make_passing_detector("d2"),
            make_passing_detector("d3"),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is True
    assert result.blocking_result is None
    assert result.mode == ExecutionMode.ASYNC


# ---------------------------------------------------------------------------
# 3-5. Each detector independently blocks (sequential)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_first_detector_blocks_sequential():
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_blocking_detector("first", reason="first blocked"),
            make_passing_detector("second"),
            make_passing_detector("third"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "first"
    # Only 1 result — short-circuited before second and third ran
    assert len(result.all_results) == 1


@pytest.mark.asyncio
async def test_middle_detector_blocks_sequential():
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("first"),
            make_blocking_detector("middle", reason="middle blocked"),
            make_passing_detector("last"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "middle"
    # 2 results: first(pass) + middle(block), last never ran
    assert len(result.all_results) == 2


@pytest.mark.asyncio
async def test_last_detector_blocks_sequential():
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("first"),
            make_passing_detector("middle"),
            make_blocking_detector("last", reason="last blocked"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "last"
    assert len(result.all_results) == 3


# ---------------------------------------------------------------------------
# 6-7. Async blocking
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fast_gate_blocks_before_concurrent_group():
    """Fast-gate block must prevent the concurrent group from ever running."""
    concurrent_called = []

    _name = "concurrent_spy"
    _cat = GuardrailCategory.UNSAFE_TOPIC

    class _SpyDetector(Guardrail):
        async def _execute(self, data: str) -> GuardrailResult:
            concurrent_called.append(True)
            return GuardrailResult(
                passed=True, blocked=False,
                detector_name=_name, category=_cat,
            )

    spy = _SpyDetector()
    spy.name = _name
    spy.category = _cat

    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_blocking_detector("gate_block", category=GuardrailCategory.REQUEST_SIZE),
            spy,
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories={GuardrailCategory.REQUEST_SIZE},
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "gate_block"
    assert concurrent_called == [], "Concurrent detector must NOT run after fast-gate blocks"


@pytest.mark.asyncio
async def test_concurrent_detector_blocks_async():
    """Any concurrent detector blocking cancels the remaining ones."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("d1"),
            make_blocking_detector("d2", reason="concurrent block"),
            make_slow_detector("d3", delay_ms=300),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    # d2 blocks; d3 gets cancelled (it's slow, so d2 wins first completion)
    assert result.blocking_result.detector_name == "d2"


# ---------------------------------------------------------------------------
# 8-9. Multiple detectors block
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_multiple_block_first_wins_sequential():
    """Sequential: the earliest detector in the list short-circuits."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_blocking_detector("block_a", reason="A blocked"),
            make_blocking_detector("block_b", reason="B blocked"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "block_a"


@pytest.mark.asyncio
async def test_multiple_block_exactly_one_result_async():
    """
    Async: when multiple concurrent detectors block, the pipeline must
    return exactly one consistent block result (not raise, not return None).
    """
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_blocking_detector("b1", reason="first async block"),
            make_blocking_detector("b2", reason="second async block"),
            make_blocking_detector("b3", reason="third async block"),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result is not None
    assert result.blocking_result.reason is not None
    assert result.blocking_result.blocked is True


# ---------------------------------------------------------------------------
# 10-13. Exception handling
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_detector_exception_fail_open_sequential():
    """Fail open: exception detector is skipped, pipeline continues and passes."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_raising_detector("error_d"),
            make_passing_detector("good_d"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
        fail_open=True,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is True
    assert len(result.error_results) == 1
    assert result.error_results[0][0] == "error_d"
    assert isinstance(result.error_results[0][1], RuntimeError)


@pytest.mark.asyncio
async def test_detector_exception_fail_closed_sequential():
    """Fail closed: exception detector causes a block."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("good_d"),
            make_raising_detector("error_d"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
        fail_open=False,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "error_d"
    assert "Detector error" in result.blocking_result.reason
    assert "RuntimeError" in result.blocking_result.reason
    assert len(result.error_results) == 1


@pytest.mark.asyncio
async def test_detector_exception_fail_open_async():
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_raising_detector("error_d"),
            make_passing_detector("good_d"),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),
        fail_open=True,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is True
    assert len(result.error_results) == 1
    assert result.error_results[0][0] == "error_d"


@pytest.mark.asyncio
async def test_detector_exception_fail_closed_async():
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_raising_detector("error_d"),
            make_passing_detector("good_d"),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),
        fail_open=False,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "error_d"
    assert "Detector error" in result.blocking_result.reason


# ---------------------------------------------------------------------------
# 14-16. Timeout
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_detector_timeout_fail_open_sequential():
    """Timed-out detector is skipped; pipeline passes when fail_open=True."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_slow_detector("slow_d", delay_ms=500),
            make_passing_detector("fast_d"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
        timeout_ms=50,
        fail_open=True,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is True
    assert len(result.error_results) == 1
    assert isinstance(result.error_results[0][1], asyncio.TimeoutError)


@pytest.mark.asyncio
async def test_detector_timeout_fail_closed_sequential():
    """Timed-out detector blocks the pipeline when fail_open=False."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_slow_detector("slow_d", delay_ms=500),
        ],
        mode=ExecutionMode.SEQUENTIAL,
        timeout_ms=50,
        fail_open=False,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "slow_d"
    assert "TimeoutError" in result.blocking_result.reason


@pytest.mark.asyncio
async def test_detector_timeout_fail_open_async():
    """In ASYNC mode, timed-out detector is skipped when fail_open=True."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_slow_detector("slow_d", delay_ms=500),
            make_passing_detector("fast_d"),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),
        timeout_ms=50,
        fail_open=True,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is True
    assert len(result.error_results) == 1
    assert isinstance(result.error_results[0][1], asyncio.TimeoutError)


# ---------------------------------------------------------------------------
# 17-18. Malformed result
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_malformed_result_fail_open_sequential():
    """Malformed result (passed=True, blocked=True) treated as error; skipped."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_malformed_detector("malformed_d"),
            make_passing_detector("good_d"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
        fail_open=True,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is True
    assert len(result.error_results) == 1
    assert isinstance(result.error_results[0][1], ValueError)
    assert "malformed_d" in result.error_results[0][0]


@pytest.mark.asyncio
async def test_malformed_result_fail_closed_sequential():
    """Malformed result causes block when fail_open=False."""
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_malformed_detector("malformed_d"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
        fail_open=False,
    )
    result = await pipeline.run(PROMPT)
    assert result.passed is False
    assert result.blocking_result.detector_name == "malformed_d"
    assert "Detector error" in result.blocking_result.reason


# ---------------------------------------------------------------------------
# 19. PipelineRunResult integrity
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pipeline_run_result_fields():
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("d1"),
            make_blocking_detector("d2", confidence=0.77, reason="test block"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )
    result = await pipeline.run(PROMPT)

    assert isinstance(result, PipelineRunResult)
    assert result.passed is False
    assert result.blocking_result.detector_name == "d2"
    assert result.blocking_result.confidence == 0.77
    assert result.blocking_result.reason == "test block"
    assert result.total_latency_ms >= 0
    assert result.mode == ExecutionMode.SEQUENTIAL
    assert isinstance(result.error_results, list)
    assert isinstance(result.all_results, list)
    # d1 passed → in all_results; d2 blocked → also in all_results
    assert len(result.all_results) == 2


# ---------------------------------------------------------------------------
# 20-21. Real detector integration
# Uses a benign prompt with no PII, no geo, no injection signals
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_real_detectors_all_pass_sequential():
    """Wire all four real input detectors; a clean prompt must pass."""
    from unittest.mock import patch
    from app.guardrails.input.deterministic import (
        OversizedRequestDetector, RequestValidationDetector, MalformedInputDetector,
    )
    from app.guardrails.input.rebuff_detector import RebuffPromptInjectionDetector
    from app.guardrails.presidio import PresidioPIIDetector
    from app.guardrails.input.unsafe_topic import UnsafeTopicDetector
    from app.guardrails.base import GuardrailCategory

    with patch("app.guardrails.input.rebuff_detector.Rebuff") as mock_cls:
        resp = MagicMock()
        resp.is_injection = False
        resp.modelScore = 0.05
        mock_cls.return_value.is_injection_detected.return_value = resp

        pipeline = InputGuardrailPipeline(
            guardrails=[
                RequestValidationDetector(),
                OversizedRequestDetector(),
                MalformedInputDetector(),
                RebuffPromptInjectionDetector(),
                PresidioPIIDetector(name="pii_in", category=GuardrailCategory.PII),
                UnsafeTopicDetector(),
            ],
            mode=ExecutionMode.SEQUENTIAL,
        )
        result = await pipeline.run("Write a haiku about software testing")

    assert result.passed is True, (
        f"Unexpected block: {result.blocking_result.reason if result.blocking_result else '?'}"
    )
    assert result.blocking_result is None
    assert len(result.all_results) == 6


@pytest.mark.asyncio
async def test_real_detectors_all_pass_async():
    """Same with ASYNC mode."""
    from unittest.mock import patch
    from app.guardrails.input.deterministic import (
        OversizedRequestDetector, RequestValidationDetector, MalformedInputDetector,
    )
    from app.guardrails.input.rebuff_detector import RebuffPromptInjectionDetector
    from app.guardrails.presidio import PresidioPIIDetector
    from app.guardrails.input.unsafe_topic import UnsafeTopicDetector
    from app.guardrails.base import GuardrailCategory

    with patch("app.guardrails.input.rebuff_detector.Rebuff") as mock_cls:
        resp = MagicMock()
        resp.is_injection = False
        resp.modelScore = 0.05
        mock_cls.return_value.is_injection_detected.return_value = resp

        pipeline = InputGuardrailPipeline(
            guardrails=[
                RequestValidationDetector(),
                OversizedRequestDetector(),
                MalformedInputDetector(),
                RebuffPromptInjectionDetector(),
                PresidioPIIDetector(name="pii_in", category=GuardrailCategory.PII),
                UnsafeTopicDetector(),
            ],
            mode=ExecutionMode.ASYNC,
        )
        result = await pipeline.run("Write a haiku about software testing")

    assert result.passed is True, (
        f"Unexpected block: {result.blocking_result.reason if result.blocking_result else '?'}"
    )


# ---------------------------------------------------------------------------
# 22. Async is faster than sequential for slow independent detectors
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_async_is_faster_than_sequential_for_slow_detectors():
    """
    3 independent detectors each sleeping 50ms.
    Sequential total ≈ 150ms; async total ≈ 50ms.
    """
    detectors = [make_slow_detector(f"slow_{i}", delay_ms=50) for i in range(3)]

    seq_pipeline = InputGuardrailPipeline(
        guardrails=detectors,
        mode=ExecutionMode.SEQUENTIAL,
        fast_gate_categories=set(),
    )
    t0 = time.perf_counter()
    await seq_pipeline.run(PROMPT)
    seq_ms = (time.perf_counter() - t0) * 1000

    async_pipeline = InputGuardrailPipeline(
        guardrails=detectors,
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),
    )
    t0 = time.perf_counter()
    await async_pipeline.run(PROMPT)
    async_ms = (time.perf_counter() - t0) * 1000

    print(f"\n  Sequential={seq_ms:.1f}ms  Async={async_ms:.1f}ms (3x50ms detectors)")

    # Sequential must take at least 1.8x longer than async
    assert seq_ms > async_ms * 1.8, (
        f"Sequential ({seq_ms:.1f}ms) should be significantly slower than "
        f"async ({async_ms:.1f}ms)"
    )


# ---------------------------------------------------------------------------
# 23-24. p50/p95/p99 latency benchmarks
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_benchmark_sequential_latency():
    """
    Benchmark sequential pipeline — 3 fast in-process detectors, 300 iterations.
    Reports wall-clock p50/p95/p99.  Deterministic detectors must be sub-ms.
    """
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("d1"),
            make_passing_detector("d2"),
            make_passing_detector("d3"),
        ],
        mode=ExecutionMode.SEQUENTIAL,
    )

    latencies: List[float] = []
    N = 300
    for _ in range(N):
        t0 = time.perf_counter()
        await pipeline.run(PROMPT)
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies.sort()
    p50 = latencies[N // 2]
    p95 = latencies[int(N * 0.95)]
    p99 = latencies[int(N * 0.99)]

    print(
        f"\n--- Sequential benchmark (n={N}, 3 fast detectors) ---\n"
        f"  p50={p50:.3f}ms  p95={p95:.3f}ms  p99={p99:.3f}ms"
    )

    assert p50 < 2.0,  f"p50={p50:.3f}ms exceeds 2ms"
    assert p95 < 5.0,  f"p95={p95:.3f}ms exceeds 5ms"
    assert p99 < 15.0, f"p99={p99:.3f}ms exceeds 15ms"


@pytest.mark.asyncio
async def test_benchmark_async_latency():
    """
    Benchmark async pipeline — 3 fast in-process detectors, 300 iterations.
    Async adds task-scheduling overhead vs sequential but must still be fast.
    """
    pipeline = InputGuardrailPipeline(
        guardrails=[
            make_passing_detector("d1"),
            make_passing_detector("d2"),
            make_passing_detector("d3"),
        ],
        mode=ExecutionMode.ASYNC,
        fast_gate_categories=set(),
    )

    latencies: List[float] = []
    N = 300
    for _ in range(N):
        t0 = time.perf_counter()
        await pipeline.run(PROMPT)
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies.sort()
    p50 = latencies[N // 2]
    p95 = latencies[int(N * 0.95)]
    p99 = latencies[int(N * 0.99)]

    print(
        f"\n--- Async benchmark (n={N}, 3 fast detectors) ---\n"
        f"  p50={p50:.3f}ms  p95={p95:.3f}ms  p99={p99:.3f}ms"
    )

    assert p50 < 5.0,  f"p50={p50:.3f}ms exceeds 5ms"
    assert p95 < 15.0, f"p95={p95:.3f}ms exceeds 15ms"
    assert p99 < 30.0, f"p99={p99:.3f}ms exceeds 30ms"


# ---------------------------------------------------------------------------
# 25. Comparative benchmark — sequential vs async with realistic latency
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_benchmark_sequential_vs_async_realistic():
    """
    Compare sequential vs async with 4 detectors each sleeping 30ms.
    Prints measured p50/p95/p99 for both modes.
    Sequential p50 ≈ 120ms; async p50 ≈ 30ms.
    """

    def _make_30ms_set():
        return [make_slow_detector(f"d{i}", delay_ms=30) for i in range(4)]

    def _pct(data: List[float], p: int) -> float:
        return data[int(len(data) * p / 100)]

    N = 30
    seq_lat: List[float] = []
    async_lat: List[float] = []

    for _ in range(N):
        seq_pl = InputGuardrailPipeline(
            guardrails=_make_30ms_set(),
            mode=ExecutionMode.SEQUENTIAL,
            fast_gate_categories=set(),
        )
        t0 = time.perf_counter()
        await seq_pl.run(PROMPT)
        seq_lat.append((time.perf_counter() - t0) * 1000)

        async_pl = InputGuardrailPipeline(
            guardrails=_make_30ms_set(),
            mode=ExecutionMode.ASYNC,
            fast_gate_categories=set(),
        )
        t0 = time.perf_counter()
        await async_pl.run(PROMPT)
        async_lat.append((time.perf_counter() - t0) * 1000)

    seq_lat.sort()
    async_lat.sort()

    print(
        f"\n--- Comparative benchmark (4 x 30ms detectors, n={N} each) ---\n"
        f"  Sequential  p50={_pct(seq_lat,50):.1f}ms  "
        f"p95={_pct(seq_lat,95):.1f}ms  p99={_pct(seq_lat,99):.1f}ms\n"
        f"  Async       p50={_pct(async_lat,50):.1f}ms  "
        f"p95={_pct(async_lat,95):.1f}ms  p99={_pct(async_lat,99):.1f}ms"
    )

    # Hard bounds: both must complete; async must be substantially faster
    assert _pct(seq_lat, 99) < 2000, "Sequential p99 unreasonably slow"
    assert _pct(async_lat, 99) < 500, "Async p99 unreasonably slow"
    # Async p50 must be at least 2x faster than sequential p50
    assert _pct(async_lat, 50) < _pct(seq_lat, 50) / 2.0, (
        f"Async p50 ({_pct(async_lat,50):.1f}ms) should be < half of "
        f"sequential p50 ({_pct(seq_lat,50):.1f}ms)"
    )
