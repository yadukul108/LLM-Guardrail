"""
FastAPI dependency providers
============================
Wires together the real detectors in the canonical pipeline order:

  1. RequestValidationDetector   (REQUEST_SIZE - fast gate)
  2. OversizedRequestDetector    (REQUEST_SIZE - fast gate)
  3. MalformedInputDetector      (PROMPT_INJECTION - cheap CPU check)
  4. PromptInjectionDetector     (PROMPT_INJECTION - patterns + DeBERTa classifier)
  5. PresidioPIIDetector         (PII - spaCy NER + recognisers)
  6. UnsafeTopicDetector         (UNSAFE_TOPIC - phrase + regex policy engine)

In ASYNC mode detectors 3-6 run concurrently after the fast gate (1-2) and the
first block cancels the rest. In SEQUENTIAL mode they run in the listed order
and the first block skips the rest.

The pipeline is built once per process (models are cached anyway) and is
fail-closed: a detector that errors or times out blocks the request.
"""

from functools import lru_cache

from app.core.config import settings
from app.services.llm_provider import MockLLMProvider, LLMProvider
from app.orchestration.pipeline import GuardrailPipeline
from app.orchestration.input_pipeline import ExecutionMode
from app.guardrails.input.deterministic import (
    OversizedRequestDetector,
    RequestValidationDetector,
    MalformedInputDetector,
)
from app.guardrails.input.injection import PromptInjectionDetector
from app.guardrails.input.unsafe_topic import UnsafeTopicDetector
from app.guardrails.output import (
    ToxicityDetector,
    OutputPIIDetector,
    ExtractionDetector,
    RelevanceDetector,
)
from app.guardrails.presidio import PresidioPIIDetector
from app.guardrails.base import GuardrailCategory


def get_llm_provider() -> LLMProvider:
    return MockLLMProvider()


def _build_input_guardrails() -> list:
    return [
        # Fast gate
        RequestValidationDetector(),
        OversizedRequestDetector(),
        MalformedInputDetector(),
        # Model-based / multi-layer (concurrent in ASYNC mode)
        PromptInjectionDetector(),
        PresidioPIIDetector(name="presidio_input_pii", category=GuardrailCategory.PII),
        UnsafeTopicDetector(),
    ]


def _build_output_guardrails() -> list:
    return [
        ToxicityDetector(fail_open=settings.guardrail_fail_open),
        OutputPIIDetector(fail_open=settings.guardrail_fail_open),
        ExtractionDetector(),
        RelevanceDetector(),
    ]


def build_pipeline(mode: ExecutionMode | None = None) -> GuardrailPipeline:
    return GuardrailPipeline(
        llm=get_llm_provider(),
        input_guardrails=_build_input_guardrails(),
        output_guardrails=_build_output_guardrails(),
        mode=mode or ExecutionMode(settings.pipeline_mode),
        fail_open=settings.guardrail_fail_open,
    )


@lru_cache(maxsize=1)
def get_pipeline() -> GuardrailPipeline:
    """FastAPI dependency: one shared pipeline per process."""
    return build_pipeline()
