from enum import Enum
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod
import time

class GuardrailCategory(str, Enum):
    PROMPT_INJECTION = "prompt_injection"
    PII = "pii"
    UNSAFE_TOPIC = "unsafe_topic"
    REQUEST_SIZE = "request_size"
    TOXICITY = "toxicity"
    OUTPUT_PII = "output_pii"
    EXTRACTION = "extraction"
    RELEVANCE = "relevance"

class GuardrailResult(BaseModel):
    passed: bool
    blocked: bool
    detector_name: str
    category: GuardrailCategory
    confidence: float = 1.0
    reason: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0

class Guardrail(ABC):
    name: str
    category: GuardrailCategory

    @abstractmethod
    async def _execute(self, data: str) -> GuardrailResult:
        pass

    async def check(self, data: str, context: Optional[Dict[str, Any]] = None) -> GuardrailResult:
        start_time = time.perf_counter()
        if hasattr(self, "_execute_with_context") and context is not None:
            result = await self._execute_with_context(data, context)
        else:
            result = await self._execute(data)
        end_time = time.perf_counter()
        result.latency_ms = (end_time - start_time) * 1000
        return result
