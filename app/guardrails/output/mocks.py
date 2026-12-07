from app.guardrails.base import Guardrail, GuardrailResult, GuardrailCategory
import asyncio

class ToxicityDetector(Guardrail):
    name = "mock_toxicity"
    category = GuardrailCategory.TOXICITY

    async def _execute(self, data: str) -> GuardrailResult:
        await asyncio.sleep(0.02)
        if "idiot" in data.lower() or "stupid" in data.lower():
            return GuardrailResult(passed=False, blocked=True, detector_name=self.name, category=self.category, reason="Toxic content detected", confidence=0.90)
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)

class OutputPIIDetector(Guardrail):
    name = "mock_output_pii"
    category = GuardrailCategory.OUTPUT_PII

    async def _execute(self, data: str) -> GuardrailResult:
        await asyncio.sleep(0.01)
        if "secret_key_" in data.lower():
            return GuardrailResult(passed=False, blocked=True, detector_name=self.name, category=self.category, reason="PII leak detected in output", confidence=1.0)
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)

class ExtractionDetector(Guardrail):
    name = "mock_extraction"
    category = GuardrailCategory.EXTRACTION

    async def _execute(self, data: str) -> GuardrailResult:
        await asyncio.sleep(0.01)
        if "you are an ai assistant" in data.lower():
            return GuardrailResult(passed=False, blocked=True, detector_name=self.name, category=self.category, reason="System prompt leakage detected", confidence=0.95)
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)

class RelevanceDetector(Guardrail):
    name = "mock_relevance"
    category = GuardrailCategory.RELEVANCE

    async def _execute(self, data: str) -> GuardrailResult:
        await asyncio.sleep(0.03)
        # Random fail condition for testing if needed
        if "off-topic response" in data.lower():
            return GuardrailResult(passed=False, blocked=True, detector_name=self.name, category=self.category, reason="Response irrelevant to input", confidence=0.75)
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)
