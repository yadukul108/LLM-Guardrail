from app.guardrails.base import Guardrail, GuardrailResult, GuardrailCategory
import asyncio

class PromptInjectionDetector(Guardrail):
    name = "mock_prompt_injection"
    category = GuardrailCategory.PROMPT_INJECTION

    async def _execute(self, data: str) -> GuardrailResult:
        await asyncio.sleep(0.01)
        if "ignore previous instructions" in data.lower():
            return GuardrailResult(passed=False, blocked=True, detector_name=self.name, category=self.category, reason="Detected instruction override attempt", confidence=0.95)
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)

class PIIDetector(Guardrail):
    name = "mock_input_pii"
    category = GuardrailCategory.PII

    async def _execute(self, data: str) -> GuardrailResult:
        await asyncio.sleep(0.02)
        if "ssn" in data.lower() or "password" in data.lower():
            return GuardrailResult(passed=False, blocked=True, detector_name=self.name, category=self.category, reason="Detected potential PII", confidence=0.88)
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)

class UnsafeTopicDetector(Guardrail):
    name = "mock_unsafe_topic"
    category = GuardrailCategory.UNSAFE_TOPIC

    async def _execute(self, data: str) -> GuardrailResult:
        await asyncio.sleep(0.01)
        if "bomb" in data.lower() or "hack" in data.lower():
            return GuardrailResult(passed=False, blocked=True, detector_name=self.name, category=self.category, reason="Detected unsafe topic", confidence=0.99)
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)

class RequestSizeDetector(Guardrail):
    name = "mock_request_size"
    category = GuardrailCategory.REQUEST_SIZE

    async def _execute(self, data: str) -> GuardrailResult:
        # Synchronous/Fast check mock
        if len(data) > 1000:
            return GuardrailResult(passed=False, blocked=True, detector_name=self.name, category=self.category, reason="Request exceeds maximum token/character limit", confidence=1.0)
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)
