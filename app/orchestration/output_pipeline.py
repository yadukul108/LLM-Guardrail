"""
Output Guardrail Pipeline — Phase 11
=====================================
Orchestrates the canonical 4-stage sequential output validation pipeline:

    LLM output
        ↓
    1. Toxicity (Detoxify)
        ↓
    2. Output PII (Presidio)
        ↓
    3. Extraction / Prompt Leakage (Canary & Secret detection)
        ↓
    4. Relevance (Semantic & task alignment)
        ↓
    Final Response (Approved)

Early-Exit Architecture:
- If an earlier guardrail blocks, downstream guardrails are NOT executed.
- Skipped detectors and per-detector latencies are tracked and recorded.
- Supports passing context (e.g., the original input prompt) to output detectors.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.core.logger import logger
from app.guardrails.base import Guardrail, GuardrailResult
from app.guardrails.output.extraction import ExtractionDetector
from app.guardrails.output.pii import OutputPIIDetector
from app.guardrails.output.relevance import RelevanceDetector
from app.guardrails.output.toxicity import ToxicityDetector


@dataclass
class OutputPipelineRunResult:
    """Detailed summary of output guardrail execution."""

    passed: bool
    blocked: bool
    blocking_result: Optional[GuardrailResult] = None
    total_latency_ms: float = 0.0
    detector_timings: Dict[str, float] = field(default_factory=dict)
    executed_detectors: List[str] = field(default_factory=list)
    skipped_detectors: List[str] = field(default_factory=list)


def build_default_output_guardrails() -> List[Guardrail]:
    """Canonical ordering of output guardrails for production."""
    return [
        ToxicityDetector(),
        OutputPIIDetector(),
        ExtractionDetector(),
        RelevanceDetector(),
    ]


class OutputGuardrailPipeline:
    """
    Executes output guardrails sequentially with early-exit short-circuiting.
    """

    def __init__(
        self,
        guardrails: Optional[List[Guardrail]] = None,
        fail_open: bool = False,
    ):
        self.guardrails: List[Guardrail] = (
            guardrails if guardrails is not None else build_default_output_guardrails()
        )
        self.fail_open = fail_open

    async def run(
        self,
        output_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> OutputPipelineRunResult:
        """
        Run output validation over the generated LLM text.
        """
        pipeline_start = time.perf_counter()
        detector_timings: Dict[str, float] = {}
        executed: List[str] = []
        skipped: List[str] = []

        total_detectors = len(self.guardrails)

        for idx, detector in enumerate(self.guardrails):
            det_name = getattr(detector, "name", detector.__class__.__name__)
            executed.append(det_name)

            try:
                res: GuardrailResult = await detector.check(output_text, context=context)
                detector_timings[det_name] = round(res.latency_ms, 2)

                if res.blocked:
                    # Early exit: Record remaining downstream detectors as skipped
                    skipped = [
                        getattr(d, "name", d.__class__.__name__)
                        for d in self.guardrails[idx + 1 :]
                    ]
                    total_time = (time.perf_counter() - pipeline_start) * 1000

                    logger.warning(
                        f"[OutputPipeline] BLOCKED by '{det_name}' "
                        f"(confidence={res.confidence:.3f}, latency={res.latency_ms:.2f}ms). "
                        f"Skipping downstream detectors: {skipped}"
                    )

                    return OutputPipelineRunResult(
                        passed=False,
                        blocked=True,
                        blocking_result=res,
                        total_latency_ms=round(total_time, 2),
                        detector_timings=detector_timings,
                        executed_detectors=executed,
                        skipped_detectors=skipped,
                    )

            except Exception as e:
                logger.error(f"[OutputPipeline] Error in detector '{det_name}': {e}", exc_info=True)
                if self.fail_open:
                    logger.warning(f"[OutputPipeline] Failing open on error in '{det_name}'.")
                    continue

                # Fail-closed
                skipped = [
                    getattr(d, "name", d.__class__.__name__)
                    for d in self.guardrails[idx + 1 :]
                ]
                total_time = (time.perf_counter() - pipeline_start) * 1000
                error_res = GuardrailResult(
                    passed=False,
                    blocked=True,
                    detector_name=det_name,
                    category=getattr(detector, "category", None),
                    reason=f"Detector error in {det_name}: {str(e)}",
                )
                return OutputPipelineRunResult(
                    passed=False,
                    blocked=True,
                    blocking_result=error_res,
                    total_latency_ms=round(total_time, 2),
                    detector_timings=detector_timings,
                    executed_detectors=executed,
                    skipped_detectors=skipped,
                )

        total_time = (time.perf_counter() - pipeline_start) * 1000
        logger.debug(
            f"[OutputPipeline] All {len(executed)} output guardrails PASSED in {total_time:.2f}ms."
        )

        return OutputPipelineRunResult(
            passed=True,
            blocked=False,
            blocking_result=None,
            total_latency_ms=round(total_time, 2),
            detector_timings=detector_timings,
            executed_detectors=executed,
            skipped_detectors=[],
        )
