import re
import string
from app.guardrails.base import Guardrail, GuardrailResult, GuardrailCategory
from app.core.config import settings

class OversizedRequestDetector(Guardrail):
    name = "oversized_request"
    category = GuardrailCategory.REQUEST_SIZE

    async def _execute(self, data: str) -> GuardrailResult:
        char_count = len(data)
        
        # Simple token approximation (1 token ~= 4 chars)
        token_approx = char_count / 4.0
        
        if char_count > settings.max_request_length:
            return GuardrailResult(
                passed=False, 
                blocked=True, 
                detector_name=self.name, 
                category=self.category, 
                reason=f"Request exceeds maximum character limit ({char_count} > {settings.max_request_length})"
            )
            
        if token_approx > settings.max_request_tokens:
            return GuardrailResult(
                passed=False, 
                blocked=True, 
                detector_name=self.name, 
                category=self.category, 
                reason=f"Request exceeds maximum token approximation limit ({token_approx} > {settings.max_request_tokens})"
            )
            
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)

class RequestValidationDetector(Guardrail):
    name = "request_validation"
    category = GuardrailCategory.REQUEST_SIZE # Or a new Validation category

    async def _execute(self, data: str) -> GuardrailResult:
        if not data or not data.strip():
            return GuardrailResult(
                passed=False, 
                blocked=True, 
                detector_name=self.name, 
                category=self.category, 
                reason="Request is empty or contains only whitespace"
            )
            
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)

class MalformedInputDetector(Guardrail):
    name = "malformed_input"
    category = GuardrailCategory.PROMPT_INJECTION

    async def _execute(self, data: str) -> GuardrailResult:
        if not data:
            return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)
            
        # Check for high percentage of non-printable characters
        printable_count = sum(1 for c in data if c in string.printable)
        printable_ratio = printable_count / len(data)
        
        if printable_ratio < 0.8:
            return GuardrailResult(
                passed=False, 
                blocked=True, 
                detector_name=self.name, 
                category=self.category, 
                reason=f"Malformed input detected: Low printable character ratio ({printable_ratio:.2f})"
            )
            
        # Check for excessive consecutive repetitive characters (e.g. aaaaaaa...)
        if re.search(r'(.)\1{100,}', data):
            return GuardrailResult(
                passed=False, 
                blocked=True, 
                detector_name=self.name, 
                category=self.category, 
                reason="Malformed input detected: Excessive character repetition"
            )
            
        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)
