"""
GuardrailPipeline — Complete End-to-End Request Lifecycle Orchestrator
======================================================================
Coordinates the complete lifecycle:

    User Request
         ↓
    [Lifecycle Initialized: request_id, timestamp]
         ↓
    Stage 1: Input Guardrails (Size, Injection, PII, Unsafe Topic)
         ↓
    [If Blocked: Record BLOCKED_INPUT, emit audit record, raise SecurityException(400)]
         ↓
    Stage 2: LLM Execution (Measures LLM latency)
         ↓
    Stage 3: Output Guardrails (Toxicity, PII, Extraction, Relevance)
         ↓
    [If Blocked: Record BLOCKED_OUTPUT, emit audit record, raise SecurityException(500)]
         ↓
    Stage 4: Final Response (Record ALLOWED, emit audit record, return output)

Security & Privacy Mandate:
- NEVER logs sensitive raw input prompt or raw output text.
- Generates safe, structured AuditRecord with request_id, timestamps, timings,
  and security decisions.
"""

import asyncio
from datetime import datetime, timezone
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid

from app.core.audit import (
    AuditLogger,
    AuditRecord,
    InputValidationAudit,
    OutputValidationAudit,
    default_audit_logger,
)
from app.core.exceptions import SecurityException
from app.core.logger import logger
from app.guardrails.base import Guardrail, GuardrailCategory
from app.orchestration.input_pipeline import (
    ExecutionMode,
    InputGuardrailPipeline,
    PipelineRunResult,
)
from app.orchestration.output_pipeline import OutputGuardrailPipeline, OutputPipelineRunResult
from app.services.llm_provider import LLMProvider


class GuardrailPipeline:
    """
    End-to-end request lifecycle guardrail orchestrator.
    """

    def __init__(
        self,
        llm: LLMProvider,
        input_guardrails: List[Guardrail],
        output_guardrails: List[Guardrail],
        mode: ExecutionMode = ExecutionMode.SEQUENTIAL,
        timeout_ms: float = 0.0,
        fail_open: bool = True,
        fast_gate_categories: Optional[Set[GuardrailCategory]] = None,
        audit_logger: Optional[AuditLogger] = None,
    ):
        self.llm = llm
        self.input_guardrails = input_guardrails
        self.output_guardrails = output_guardrails
        self.audit_logger = audit_logger or default_audit_logger

        self.input_pipeline = InputGuardrailPipeline(
            guardrails=input_guardrails,
            mode=mode,
            timeout_ms=timeout_ms,
            fail_open=fail_open,
            fast_gate_categories=fast_gate_categories,
        )

        self.output_pipeline = OutputGuardrailPipeline(
            guardrails=output_guardrails,
            fail_open=fail_open,
        )

    async def run(
        self,
        prompt: str,
        request_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> str:
        """
        Execute request lifecycle and return the final approved response string.
        Raises SecurityException with status_code=400 or 500 if blocked.
        """
        response_text, _ = await self.run_with_audit(
            prompt=prompt,
            request_id=request_id,
            user_id=user_id,
        )
        return response_text

    async def run_with_audit(
        self,
        prompt: str,
        request_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Tuple[str, AuditRecord]:
        """
        Execute complete request lifecycle and return both the approved response
        and the structured privacy-safe AuditRecord.
        """
        req_id = request_id or str(uuid.uuid4())
        req_timestamp = datetime.now(timezone.utc).isoformat()
        lifecycle_start = time.perf_counter()

        logger.info(f"[GuardrailPipeline] Starting request lifecycle (request_id={req_id})")

        # -------------------------------------------------------------
        # STAGE 1: INPUT GUARDRAILS
        # -------------------------------------------------------------
        input_res: PipelineRunResult = await self.input_pipeline.run(prompt)

        input_audit = InputValidationAudit(
            passed=input_res.passed,
            blocked=not input_res.passed,
            blocking_detector=(
                input_res.blocking_result.detector_name
                if not input_res.passed and input_res.blocking_result
                else None
            ),
            blocking_category=(
                input_res.blocking_result.category.value
                if not input_res.passed
                and input_res.blocking_result
                and input_res.blocking_result.category
                else None
            ),
            detector_timings=input_res.detector_timings,
            skipped_detectors=input_res.skipped_detectors,
            total_latency_ms=round(input_res.total_latency_ms, 2),
        )

        if not input_res.passed:
            total_latency = (time.perf_counter() - lifecycle_start) * 1000
            br = input_res.blocking_result
            blocking_reason = br.reason if br else "Input blocked by security policy"

            # Create and emit privacy-safe audit record (no raw prompt!)
            audit_record = AuditRecord(
                request_id=req_id,
                timestamp=req_timestamp,
                user_id=user_id,
                prompt_length=len(prompt),
                response_length=0,
                input_validation=input_audit,
                llm_latency_ms=0.0,
                output_validation=OutputValidationAudit(
                    passed=False,
                    blocked=False,
                    detector_timings={},
                    skipped_detectors=[
                        getattr(d, "name", d.__class__.__name__)
                        for d in self.output_guardrails
                    ],
                    total_latency_ms=0.0,
                ),
                total_latency_ms=round(total_latency, 2),
                final_decision="BLOCKED_INPUT",
                blocking_reason=blocking_reason,
            )
            self.audit_logger.record(audit_record)

            logger.warning(
                f"[GuardrailPipeline] Request {req_id} BLOCKED at INPUT by '{input_audit.blocking_detector}': {blocking_reason}"
            )
            raise SecurityException(
                detail=f"Input blocked: {blocking_reason}",
                status_code=400,
                request_id=req_id,
                audit_record=audit_record,
            )

        logger.debug(
            f"[GuardrailPipeline] Input guardrails passed in {input_res.total_latency_ms:.2f}ms."
        )

        # -------------------------------------------------------------
        # STAGE 2: LLM INFERENCE
        # -------------------------------------------------------------
        llm_start = time.perf_counter()
        response_text = await self.llm.generate(prompt)
        llm_latency_ms = (time.perf_counter() - llm_start) * 1000

        logger.debug(
            f"[GuardrailPipeline] LLM generated response in {llm_latency_ms:.2f}ms."
        )

        # -------------------------------------------------------------
        # STAGE 3: OUTPUT GUARDRAILS (Sequential Early-Exit)
        # -------------------------------------------------------------
        out_res: OutputPipelineRunResult = await self.output_pipeline.run(
            response_text,
            context={"prompt": prompt},
        )

        output_audit = OutputValidationAudit(
            passed=out_res.passed,
            blocked=not out_res.passed,
            blocking_detector=(
                out_res.blocking_result.detector_name
                if not out_res.passed and out_res.blocking_result
                else None
            ),
            blocking_category=(
                out_res.blocking_result.category.value
                if not out_res.passed
                and out_res.blocking_result
                and getattr(out_res.blocking_result, "category", None)
                else None
            ),
            detector_timings=out_res.detector_timings,
            skipped_detectors=out_res.skipped_detectors,
            total_latency_ms=round(out_res.total_latency_ms, 2),
        )

        if not out_res.passed:
            total_latency = (time.perf_counter() - lifecycle_start) * 1000
            br = out_res.blocking_result
            blocking_reason = br.reason if br else "Output blocked by security policy"

            # Create and emit privacy-safe audit record (no raw response!)
            audit_record = AuditRecord(
                request_id=req_id,
                timestamp=req_timestamp,
                user_id=user_id,
                prompt_length=len(prompt),
                response_length=len(response_text),
                input_validation=input_audit,
                llm_latency_ms=round(llm_latency_ms, 2),
                output_validation=output_audit,
                total_latency_ms=round(total_latency, 2),
                final_decision="BLOCKED_OUTPUT",
                blocking_reason=blocking_reason,
            )
            self.audit_logger.record(audit_record)

            logger.warning(
                f"[GuardrailPipeline] Request {req_id} BLOCKED at OUTPUT by '{output_audit.blocking_detector}': {blocking_reason}"
            )
            raise SecurityException(
                detail=f"Output blocked: {blocking_reason}",
                status_code=500,
                request_id=req_id,
                audit_record=audit_record,
            )

        # -------------------------------------------------------------
        # STAGE 4: FINAL APPROVAL
        # -------------------------------------------------------------
        total_latency = (time.perf_counter() - lifecycle_start) * 1000

        audit_record = AuditRecord(
            request_id=req_id,
            timestamp=req_timestamp,
            user_id=user_id,
            prompt_length=len(prompt),
            response_length=len(response_text),
            input_validation=input_audit,
            llm_latency_ms=round(llm_latency_ms, 2),
            output_validation=output_audit,
            total_latency_ms=round(total_latency, 2),
            final_decision="ALLOWED",
            blocking_reason=None,
        )
        self.audit_logger.record(audit_record)

        logger.info(
            f"[GuardrailPipeline] Request {req_id} ALLOWED in {total_latency:.2f}ms "
            f"(input: {input_res.total_latency_ms:.2f}ms, llm: {llm_latency_ms:.2f}ms, output: {out_res.total_latency_ms:.2f}ms)"
        )

        return response_text, audit_record
