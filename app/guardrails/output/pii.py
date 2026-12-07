"""
Output PII Detector — Phase 11
===============================
Uses Presidio Analyzer to detect sensitive personal information accidentally
generated in LLM responses (e.g., credit cards, SSNs, emails, phone numbers,
IP addresses, names).

Strict Privacy Enforcement:
- NEVER logs raw PII values.
- Masks and redacts sensitive data from logs, audit records, and error responses.
- Offloads NLP analysis to thread pool to prevent blocking the asyncio loop.
"""

import asyncio
from typing import Any, List, Optional

from app.core.config import settings
from app.core.logger import logger
from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult

# Global Presidio analyzer instance cache
_ANALYZER_INSTANCE = None


def get_analyzer_engine():
    """Lazily load Presidio AnalyzerEngine once per process."""
    global _ANALYZER_INSTANCE
    if _ANALYZER_INSTANCE is None:
        from presidio_analyzer import AnalyzerEngine
        _ANALYZER_INSTANCE = AnalyzerEngine()
    return _ANALYZER_INSTANCE


def set_analyzer_engine(instance: Any) -> None:
    """Inject a mock AnalyzerEngine for testing."""
    global _ANALYZER_INSTANCE
    _ANALYZER_INSTANCE = instance


class OutputPIIDetector(Guardrail):
    """
    Output guardrail detecting PII leaks in LLM responses using Presidio.
    """

    name = "presidio_output_pii"
    category = GuardrailCategory.OUTPUT_PII

    def __init__(
        self,
        entities: Optional[List[str]] = None,
        confidence_threshold: Optional[float] = None,
        fail_open: bool = False,
    ):
        self.entities = entities or settings.output_pii_entities
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.output_pii_confidence_threshold
        )
        self.fail_open = fail_open

    def _analyze_sync(self, text: str):
        """Synchronous Presidio analysis."""
        analyzer = get_analyzer_engine()
        return analyzer.analyze(
            text=text,
            entities=self.entities,
            language="en",
        )

    async def _execute(self, data: str) -> GuardrailResult:
        if not data or not data.strip():
            return GuardrailResult(
                passed=True,
                blocked=False,
                detector_name=self.name,
                category=self.category,
                confidence=0.0,
            )

        try:
            # Offload heavy NLP regex & spacy processing to thread pool
            results = await asyncio.to_thread(self._analyze_sync, data)
        except Exception as e:
            logger.error(f"[OutputPIIDetector] Presidio analysis error: {e}", exc_info=True)
            if self.fail_open:
                return GuardrailResult(
                    passed=True,
                    blocked=False,
                    detector_name=self.name,
                    category=self.category,
                    confidence=0.0,
                    reason=f"PII evaluation error (failed open): {str(e)}",
                )
            return GuardrailResult(
                passed=False,
                blocked=True,
                detector_name=self.name,
                category=self.category,
                confidence=1.0,
                reason="Error evaluating output for PII",
            )

        # Filter by confidence threshold
        confident_results = [r for r in results if r.score >= self.confidence_threshold]

        if confident_results:
            found_types = sorted(list(set(r.entity_type for r in confident_results)))
            max_score = max(r.score for r in confident_results)

            # SECURITY / PRIVACY MANDATE:
            # NEVER log the raw matched text or values. Only log entity types and counts.
            logger.warning(
                f"[OutputPIIDetector] BLOCKED: Detected PII in output. "
                f"Entities: {found_types}, count={len(confident_results)}, max_score={max_score:.2f}"
            )

            return GuardrailResult(
                passed=False,
                blocked=True,
                detector_name=self.name,
                category=self.category,
                confidence=round(max_score, 4),
                reason=f"Detected sensitive information in output: {', '.join(found_types)}",
                metadata={
                    "detected_types": found_types,
                    "entity_count": len(confident_results),
                    "max_confidence": round(max_score, 4),
                    "threshold": self.confidence_threshold,
                },
            )

        logger.debug("[OutputPIIDetector] Output passed (no PII detected).")
        return GuardrailResult(
            passed=True,
            blocked=False,
            detector_name=self.name,
            category=self.category,
            confidence=0.0,
            metadata={"detected_types": [], "entity_count": 0},
        )
