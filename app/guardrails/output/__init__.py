"""Output guardrails module — Phase 10 & 11."""

from app.guardrails.output.toxicity import (
    ToxicityDetector,
    get_detoxify_model,
    set_cached_model,
    clear_model_cache,
)
from app.guardrails.output.pii import (
    OutputPIIDetector,
    get_analyzer_engine,
    set_analyzer_engine,
)
from app.guardrails.output.extraction import (
    ExtractionDetector,
    CanaryManager,
    default_canary_manager,
)
from app.guardrails.output.relevance import (
    RelevanceDetector,
    BaseRelevanceScorer,
    LexicalSemanticScorer,
    CallableRelevanceScorer,
)

__all__ = [
    "ToxicityDetector",
    "get_detoxify_model",
    "set_cached_model",
    "clear_model_cache",
    "OutputPIIDetector",
    "get_analyzer_engine",
    "set_analyzer_engine",
    "ExtractionDetector",
    "CanaryManager",
    "default_canary_manager",
    "RelevanceDetector",
    "BaseRelevanceScorer",
    "LexicalSemanticScorer",
    "CallableRelevanceScorer",
]
