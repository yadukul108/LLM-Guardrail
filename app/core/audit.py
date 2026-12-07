"""
Audit Record & Security Audit Logger — Phase 12
================================================
Implements structured, privacy-preserving audit records for every request lifecycle.

Privacy Mandates:
- NEVER logs sensitive raw input prompt or raw LLM output text.
- Captures sanitized metadata: prompt length, response length, request ID,
  ISO-8601 timestamp, per-detector timings, skipped detectors, LLM latency,
  total latency, and final security decision.
"""

from collections import deque
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.core.logger import logger


class InputValidationAudit(BaseModel):
    """Audit summary of input guardrail stage."""
    passed: bool
    blocked: bool
    blocking_detector: Optional[str] = None
    blocking_category: Optional[str] = None
    detector_timings: Dict[str, float] = Field(default_factory=dict)
    skipped_detectors: List[str] = Field(default_factory=list)
    total_latency_ms: float = 0.0


class OutputValidationAudit(BaseModel):
    """Audit summary of output guardrail stage."""
    passed: bool
    blocked: bool
    blocking_detector: Optional[str] = None
    blocking_category: Optional[str] = None
    detector_timings: Dict[str, float] = Field(default_factory=dict)
    skipped_detectors: List[str] = Field(default_factory=list)
    total_latency_ms: float = 0.0


class AuditRecord(BaseModel):
    """
    Complete privacy-safe audit record for an end-to-end request lifecycle.
    """
    request_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    user_id: Optional[str] = None
    prompt_length: int
    response_length: int = 0
    input_validation: InputValidationAudit
    llm_latency_ms: float = 0.0
    output_validation: OutputValidationAudit
    total_latency_ms: float
    final_decision: str  # "ALLOWED", "BLOCKED_INPUT", "BLOCKED_OUTPUT"
    blocking_reason: Optional[str] = None

    def to_safe_dict(self) -> Dict[str, Any]:
        """Return audit dictionary guaranteeing zero raw input/output exposure."""
        data = self.model_dump()
        return data


class AuditLogger:
    """
    In-memory and structured JSON logger for lifecycle audit records.
    Maintains a rolling ring buffer of recent requests for telemetry and verification.
    """

    def __init__(self, max_history: int = 1000):
        self._history: deque[AuditRecord] = deque(maxlen=max_history)

    def record(self, record: AuditRecord) -> None:
        """Store record and emit structured log."""
        self._history.append(record)

        # Emit privacy-safe structured JSON log (contains no raw prompt/output)
        log_payload = record.model_dump_json()
        if record.final_decision == "ALLOWED":
            logger.info(f"[AUDIT:ALLOWED] {log_payload}")
        else:
            logger.warning(f"[AUDIT:{record.final_decision}] {log_payload}")

    def get_latest(self) -> Optional[AuditRecord]:
        """Retrieve most recent audit record."""
        return self._history[-1] if self._history else None

    def get_by_request_id(self, request_id: str) -> Optional[AuditRecord]:
        """Find an audit record by request ID."""
        for rec in reversed(self._history):
            if rec.request_id == request_id:
                return rec
        return None

    def all_records(self) -> List[AuditRecord]:
        """Return all audit records currently in buffer."""
        return list(self._history)

    def clear(self) -> None:
        """Clear audit history (useful for test isolation)."""
        self._history.clear()


# Global default audit logger
default_audit_logger = AuditLogger()
