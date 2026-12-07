"""
Early-exit instrumented pipeline — Phase 8
===========================================

Key additions over Phase 7
---------------------------
1. DetectorConfig  — wraps a Guardrail with a numeric priority and an
   optional `is_blocking` flag that controls whether a block from this
   detector causes early-exit (True) or merely records a vote (False).

2. PipelineRunResult gains three new fields:
   - skipped_detectors   list[str]          Names of detectors that did NOT run
   - detector_timings    dict[str, float]    Per-detector wall-clock latency (ms)
   - invocation_count    int                 How many detectors actually ran

3. InputGuardrailPipeline accepts a list[DetectorConfig] (or plain
   list[Guardrail] for backwards compatibility).  Configs are sorted by
   priority before execution so that cheap, high-priority detectors always
   run first regardless of the order they appear in the constructor call.

Why sorting by priority ≠ just ordering the list
-------------------------------------------------
Explicit priorities decouple "what the operator configured" from "what the
pipeline actually runs first."  A future dynamic policy engine could adjust
priority weights at runtime without reordering the configuration list.

Why early-exit and async solve different problems
-------------------------------------------------
Early-exit (sequential, short-circuit):
    Solves COST.  When a cheap detector rejects a request you avoid paying
    the latency AND the per-call cost of every downstream detector.
    Example: an 8,000-character request is detected by OversizedRequest in
    <0.1ms.  Without early-exit, Presidio (20ms) and Rebuff (50ms+) would
    still execute — wasting ~70ms and model API credits for a request that
    was always going to be rejected.

Async (concurrent):
    Solves LATENCY on the happy path.  When all detectors pass, you pay
    max(detector_latencies) instead of sum(detector_latencies).
    Example: Presidio(30ms) + Rebuff(50ms) run concurrently → 50ms total
    instead of 80ms sequential.

They compose: in async mode the fast-gate still provides early-exit for
microsecond checks; the concurrent group provides the latency benefit on
the clean-request path.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult
from app.core.logger import logger


# ---------------------------------------------------------------------------
# Execution mode
# ---------------------------------------------------------------------------

class ExecutionMode(str, Enum):
    SEQUENTIAL = "sequential"
    ASYNC = "async"


# ---------------------------------------------------------------------------
# Detector configuration (priority + blocking behaviour)
# ---------------------------------------------------------------------------

@dataclass
class DetectorConfig:
    """
    Wraps a guardrail with scheduling metadata.

    Parameters
    ----------
    guardrail:
        The detector to run.
    priority:
        Lower number = runs first.  Detectors with equal priority run in
        the order they were configured.  Default = 100.
    is_early_exit:
        If True (default), a block from this detector immediately stops the
        pipeline and skips all lower-priority detectors.
        If False, a block is recorded but execution continues so that all
        detectors produce a result (useful for audit/logging policies).
    """
    guardrail: Guardrail
    priority: int = 100
    is_early_exit: bool = True

    # Convenience property delegating to the wrapped guardrail
    @property
    def name(self) -> str:
        return self.guardrail.name

    @property
    def category(self) -> GuardrailCategory:
        return self.guardrail.category


def _to_configs(guardrails: List[Guardrail | DetectorConfig]) -> List[DetectorConfig]:
    """Accept either plain Guardrail or DetectorConfig; normalise to DetectorConfig."""
    result = []
    for i, item in enumerate(guardrails):
        if isinstance(item, DetectorConfig):
            result.append(item)
        else:
            result.append(DetectorConfig(guardrail=item, priority=100 + i))
    return result


# ---------------------------------------------------------------------------
# Pipeline result — now with instrumentation
# ---------------------------------------------------------------------------

class PipelineRunResult:
    """
    Full audit record of a single pipeline execution.

    Fields
    ------
    passed              True if no detector blocked.
    blocking_result     The GuardrailResult that caused the block (or None).
    all_results         Results for every detector that actually ran.
    skipped_detectors   Names of detectors that were skipped due to early-exit.
    detector_timings    {detector_name: latency_ms} for every detector that ran.
    invocation_count    len(all_results) — how many detectors executed.
    total_latency_ms    Wall-clock time from pipeline.run() entry to return.
    mode                Which ExecutionMode was used.
    error_results       [(name, exception)] for detectors that raised.
    """

    __slots__ = (
        "passed", "blocking_result", "all_results",
        "skipped_detectors", "detector_timings", "invocation_count",
        "total_latency_ms", "mode", "error_results",
    )

    def __init__(
        self,
        passed: bool,
        blocking_result: Optional[GuardrailResult],
        all_results: List[GuardrailResult],
        skipped_detectors: List[str],
        detector_timings: Dict[str, float],
        total_latency_ms: float,
        mode: ExecutionMode,
        error_results: List[Tuple[str, Exception]],
    ):
        self.passed = passed
        self.blocking_result = blocking_result
        self.all_results = all_results
        self.skipped_detectors = skipped_detectors
        self.detector_timings = detector_timings
        self.invocation_count = len(all_results)
        self.total_latency_ms = total_latency_ms
        self.mode = mode
        self.error_results = error_results

    def __repr__(self) -> str:  # pragma: no cover
        status = "PASS" if self.passed else f"BLOCK({self.blocking_result.detector_name})"
        return (
            f"PipelineRunResult({status} "
            f"ran={self.invocation_count} "
            f"skipped={self.skipped_detectors} "
            f"total={self.total_latency_ms:.2f}ms)"
        )


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

class InputGuardrailPipeline:
    """
    Dual-mode input guardrail pipeline with early-exit instrumentation.

    Parameters
    ----------
    guardrails:
        List of Guardrail or DetectorConfig objects.  Wrapped automatically
        if plain Guardrails are passed (priority defaults to insertion order).
    mode:
        ExecutionMode.SEQUENTIAL (default) or ExecutionMode.ASYNC.
    timeout_ms:
        Per-detector timeout. 0 = no timeout.
    fail_open:
        True  → detector errors/timeouts are skipped (request continues).
        False → detector errors/timeouts cause a block.
    fast_gate_categories:
        Categories always run sequentially first in ASYNC mode.
        Default: {REQUEST_SIZE}.
    """

    DEFAULT_FAST_GATE: Set[GuardrailCategory] = {GuardrailCategory.REQUEST_SIZE}

    def __init__(
        self,
        guardrails: List[Guardrail | DetectorConfig],
        mode: ExecutionMode = ExecutionMode.SEQUENTIAL,
        timeout_ms: float = 0.0,
        fail_open: bool = True,
        fast_gate_categories: Optional[Set[GuardrailCategory]] = None,
    ):
        # Normalise to DetectorConfig and sort by priority (stable)
        configs = _to_configs(guardrails)
        configs.sort(key=lambda c: c.priority)

        self.configs = configs
        self.mode = mode
        self.timeout_ms = timeout_ms
        self.fail_open = fail_open
        self.fast_gate_categories = (
            fast_gate_categories
            if fast_gate_categories is not None
            else self.DEFAULT_FAST_GATE
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, prompt: str) -> PipelineRunResult:
        """Execute guardrails and return a fully instrumented PipelineRunResult."""
        start = time.perf_counter()

        if self.mode == ExecutionMode.SEQUENTIAL:
            result = await self._run_sequential(prompt)
        else:
            result = await self._run_async(prompt)

        result.total_latency_ms = (time.perf_counter() - start) * 1000
        return result

    # ------------------------------------------------------------------
    # MODE A — Sequential with explicit early-exit tracking
    # ------------------------------------------------------------------

    async def _run_sequential(self, prompt: str) -> PipelineRunResult:
        all_results: List[GuardrailResult] = []
        detector_timings: Dict[str, float] = {}
        error_results: List[Tuple[str, Exception]] = []
        all_names = [c.name for c in self.configs]

        for idx, config in enumerate(self.configs):
            result, exc = await self._safe_check(config.guardrail, prompt)

            if exc is not None:
                error_results.append((config.name, exc))
                if not self.fail_open:
                    block_result = self._error_result(config.guardrail, exc)
                    all_results.append(block_result)
                    detector_timings[config.name] = 0.0
                    skipped = all_names[idx + 1:]
                    return self._make_result(
                        passed=False,
                        blocking_result=block_result,
                        all_results=all_results,
                        skipped=skipped,
                        timings=detector_timings,
                        errors=error_results,
                    )
                logger.warning(
                    f"[pipeline:seq] '{config.name}' error (fail_open): {exc}"
                )
                detector_timings[config.name] = 0.0
                continue

            if self._is_malformed(result):
                exc = ValueError(f"Malformed GuardrailResult from {config.name}")
                error_results.append((config.name, exc))
                logger.error(f"[pipeline:seq] Malformed result from '{config.name}'")
                if not self.fail_open:
                    block_result = self._error_result(config.guardrail, exc)
                    all_results.append(block_result)
                    detector_timings[config.name] = 0.0
                    skipped = all_names[idx + 1:]
                    return self._make_result(
                        passed=False,
                        blocking_result=block_result,
                        all_results=all_results,
                        skipped=skipped,
                        timings=detector_timings,
                        errors=error_results,
                    )
                detector_timings[config.name] = 0.0
                continue

            # Record timing from the result (set by Guardrail.check())
            detector_timings[config.name] = result.latency_ms
            all_results.append(result)

            if result.blocked:
                logger.warning(
                    f"[pipeline:seq] BLOCKED by '{config.name}' "
                    f"(priority={config.priority}, "
                    f"confidence={result.confidence:.3f}, "
                    f"latency={result.latency_ms:.2f}ms): {result.reason}"
                )
                if config.is_early_exit:
                    skipped = all_names[idx + 1:]
                    logger.info(
                        f"[pipeline:seq] Early-exit: skipping {skipped}"
                    )
                    return self._make_result(
                        passed=False,
                        blocking_result=result,
                        all_results=all_results,
                        skipped=skipped,
                        timings=detector_timings,
                        errors=error_results,
                    )
                # is_early_exit=False: record vote but continue
                logger.debug(
                    f"[pipeline:seq] '{config.name}' blocked but "
                    f"is_early_exit=False — continuing"
                )
                continue

            logger.debug(
                f"[pipeline:seq] '{config.name}' PASSED "
                f"(latency={result.latency_ms:.2f}ms)"
            )

        return self._make_result(
            passed=True,
            blocking_result=None,
            all_results=all_results,
            skipped=[],
            timings=detector_timings,
            errors=error_results,
        )

    # ------------------------------------------------------------------
    # MODE B — Async with fast-gate + cancellation
    # ------------------------------------------------------------------

    async def _run_async(self, prompt: str) -> PipelineRunResult:
        all_results: List[GuardrailResult] = []
        detector_timings: Dict[str, float] = {}
        error_results: List[Tuple[str, Exception]] = []

        fast_gate_configs = [c for c in self.configs if c.category in self.fast_gate_categories]
        concurrent_configs = [c for c in self.configs if c.category not in self.fast_gate_categories]
        all_concurrent_names = [c.name for c in concurrent_configs]

        # --- Fast gate (sequential) ---
        for config in fast_gate_configs:
            result, exc = await self._safe_check(config.guardrail, prompt)

            if exc is not None:
                error_results.append((config.name, exc))
                detector_timings[config.name] = 0.0
                if not self.fail_open:
                    block_result = self._error_result(config.guardrail, exc)
                    all_results.append(block_result)
                    # All concurrent detectors are skipped
                    return self._make_result(
                        passed=False,
                        blocking_result=block_result,
                        all_results=all_results,
                        skipped=all_concurrent_names,
                        timings=detector_timings,
                        errors=error_results,
                    )
                logger.warning(f"[pipeline:async:gate] '{config.name}' error (fail_open): {exc}")
                continue

            if self._is_malformed(result):
                exc = ValueError(f"Malformed GuardrailResult from {config.name}")
                error_results.append((config.name, exc))
                detector_timings[config.name] = 0.0
                if not self.fail_open:
                    block_result = self._error_result(config.guardrail, exc)
                    all_results.append(block_result)
                    return self._make_result(
                        passed=False,
                        blocking_result=block_result,
                        all_results=all_results,
                        skipped=all_concurrent_names,
                        timings=detector_timings,
                        errors=error_results,
                    )
                continue

            detector_timings[config.name] = result.latency_ms
            all_results.append(result)

            if result.blocked and config.is_early_exit:
                logger.warning(
                    f"[pipeline:async:gate] BLOCKED by '{config.name}'. "
                    f"Skipping concurrent group: {all_concurrent_names}"
                )
                return self._make_result(
                    passed=False,
                    blocking_result=result,
                    all_results=all_results,
                    skipped=all_concurrent_names,
                    timings=detector_timings,
                    errors=error_results,
                )

        # --- Concurrent group ---
        if not concurrent_configs:
            return self._make_result(
                passed=True,
                blocking_result=None,
                all_results=all_results,
                skipped=[],
                timings=detector_timings,
                errors=error_results,
            )

        # Map task → config for attribution
        task_to_config: Dict[asyncio.Task, DetectorConfig] = {
            asyncio.ensure_future(self._safe_check(c.guardrail, prompt)): c
            for c in concurrent_configs
        }

        blocking_result: Optional[GuardrailResult] = None
        skipped_names: List[str] = []

        pending = set(task_to_config.keys())
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                config = task_to_config[task]
                result, exc = task.result()

                if exc is not None:
                    error_results.append((config.name, exc))
                    detector_timings[config.name] = 0.0
                    if not self.fail_open:
                        for t in pending:
                            t.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        skipped_names = [task_to_config[t].name for t in pending]
                        block_result = self._error_result(config.guardrail, exc)
                        all_results.append(block_result)
                        return self._make_result(
                            passed=False,
                            blocking_result=block_result,
                            all_results=all_results,
                            skipped=skipped_names,
                            timings=detector_timings,
                            errors=error_results,
                        )
                    logger.warning(f"[pipeline:async] '{config.name}' error (fail_open): {exc}")
                    continue

                if self._is_malformed(result):
                    exc = ValueError(f"Malformed from {config.name}")
                    error_results.append((config.name, exc))
                    detector_timings[config.name] = 0.0
                    if not self.fail_open:
                        for t in pending:
                            t.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        skipped_names = [task_to_config[t].name for t in pending]
                        block_result = self._error_result(config.guardrail, exc)
                        all_results.append(block_result)
                        return self._make_result(
                            passed=False,
                            blocking_result=block_result,
                            all_results=all_results,
                            skipped=skipped_names,
                            timings=detector_timings,
                            errors=error_results,
                        )
                    continue

                detector_timings[config.name] = result.latency_ms
                all_results.append(result)

                if result.blocked and blocking_result is None and config.is_early_exit:
                    blocking_result = result
                    # Cancel all remaining pending tasks
                    skipped_names = [task_to_config[t].name for t in pending]
                    logger.warning(
                        f"[pipeline:async] BLOCKED by '{config.name}'. "
                        f"Cancelling pending: {skipped_names}"
                    )
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    pending.clear()
                    break

        if blocking_result is not None:
            return self._make_result(
                passed=False,
                blocking_result=blocking_result,
                all_results=all_results,
                skipped=skipped_names,
                timings=detector_timings,
                errors=error_results,
            )

        return self._make_result(
            passed=True,
            blocking_result=None,
            all_results=all_results,
            skipped=[],
            timings=detector_timings,
            errors=error_results,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_result(
        self,
        passed: bool,
        blocking_result: Optional[GuardrailResult],
        all_results: List[GuardrailResult],
        skipped: List[str],
        timings: Dict[str, float],
        errors: List[Tuple[str, Exception]],
    ) -> PipelineRunResult:
        return PipelineRunResult(
            passed=passed,
            blocking_result=blocking_result,
            all_results=all_results,
            skipped_detectors=skipped,
            detector_timings=timings,
            total_latency_ms=0.0,   # filled in by run()
            mode=self.mode,
            error_results=errors,
        )

    async def _safe_check(
        self, guardrail: Guardrail, prompt: str
    ) -> Tuple[Optional[GuardrailResult], Optional[Exception]]:
        try:
            if self.timeout_ms > 0:
                result = await asyncio.wait_for(
                    guardrail.check(prompt), timeout=self.timeout_ms / 1000.0
                )
            else:
                result = await guardrail.check(prompt)
            return result, None
        except asyncio.TimeoutError as exc:
            logger.warning(f"[pipeline] '{guardrail.name}' timed out after {self.timeout_ms}ms")
            return None, exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"[pipeline] '{guardrail.name}' raised: {exc}", exc_info=False)
            return None, exc

    @staticmethod
    def _is_malformed(result: Optional[GuardrailResult]) -> bool:
        if result is None:
            return True
        if result.blocked and result.passed:
            return True
        if not result.blocked and not result.passed:
            return True
        return False

    @staticmethod
    def _error_result(guardrail: Guardrail, exc: Exception) -> GuardrailResult:
        return GuardrailResult(
            passed=False,
            blocked=True,
            detector_name=guardrail.name,
            category=guardrail.category,
            confidence=1.0,
            reason=f"Detector error: {type(exc).__name__}",
            metadata={"error": str(exc)},
        )
