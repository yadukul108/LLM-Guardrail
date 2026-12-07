"""
Detoxify Toxicity Guardrail — Phase 10
=======================================
Implements output toxicity detection using the Detoxify library.
Evaluates generated LLM responses for toxicity, insults, threats,
identity attacks, and severe toxicity.

Key Architectural Properties:
1. Singleton model caching per process/worker (weights loaded once).
2. Non-blocking inference offloaded to asyncio thread pool.
3. PyTorch inference mode / no_grad execution.
4. Separate tracking of inference latency vs request latency.
5. Standard GuardrailResult with full auxiliary category scores preserved in metadata.
"""

import asyncio
import threading
import time
from typing import Any, Dict, Optional

from app.core.config import (
    SUPPORTED_TOXICITY_DEVICES,
    SUPPORTED_TOXICITY_MODELS,
    settings,
)
from app.core.logger import logger
from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult

# Global model cache and lock to prevent concurrent re-initialization per worker
_MODEL_CACHE: Dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def get_detoxify_model(model_name: str, device: str = "cpu") -> Any:
    """
    Get or lazily load a Detoxify model instance.
    Cached as a singleton per (model_name, device) per worker process.
    """
    cache_key = f"{model_name}:{device}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        logger.info(f"[ToxicityDetector] Loading Detoxify model '{model_name}' on device '{device}'...")
        load_start = time.perf_counter()
        
        try:
            from detoxify import Detoxify
            model = Detoxify(model_name, device=device)
        except ImportError as e:
            logger.error("[ToxicityDetector] Detoxify library is not installed.")
            raise ImportError(
                "detoxify is required for ToxicityDetector. Install via 'pip install detoxify'."
            ) from e
        except Exception as e:
            logger.error(f"[ToxicityDetector] Failed to load Detoxify model '{model_name}': {e}")
            raise

        load_duration_ms = (time.perf_counter() - load_start) * 1000
        logger.info(
            f"[ToxicityDetector] Successfully loaded '{model_name}' in {load_duration_ms:.2f}ms"
        )
        _MODEL_CACHE[cache_key] = model
        return model


def set_cached_model(model_name: str, instance: Any, device: str = "cpu") -> None:
    """
    Inject a model instance (or mock) into the cache for testing without network downloads.
    """
    cache_key = f"{model_name}:{device}"
    with _MODEL_LOCK:
        _MODEL_CACHE[cache_key] = instance


def clear_model_cache() -> None:
    """Clear all cached model instances."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


class ToxicityDetector(Guardrail):
    """
    Output guardrail detecting toxic content using Detoxify.
    
    Attributes:
        name: Identifier for the detector ("detoxify_toxicity").
        category: GuardrailCategory.TOXICITY.
        model_name: Detoxify model variant (e.g. "unbiased", "original", "multilingual").
        threshold: Confidence cutoff [0.0, 1.0] for blocking. Default 0.5.
        device: PyTorch device ('cpu' or 'cuda').
    """

    name = "detoxify_toxicity"
    category = GuardrailCategory.TOXICITY

    def __init__(
        self,
        model_name: Optional[str] = None,
        threshold: Optional[float] = None,
        device: Optional[str] = None,
        fail_open: bool = True,
    ):
        self.model_name = model_name or settings.toxicity_model
        self.threshold = threshold if threshold is not None else settings.toxicity_threshold
        self.device = device or settings.toxicity_device
        self.fail_open = fail_open

        # Validate configuration
        self._validate_config()

    def _validate_config(self) -> None:
        if self.model_name not in SUPPORTED_TOXICITY_MODELS:
            raise ValueError(
                f"Invalid model_name '{self.model_name}'. Must be one of {SUPPORTED_TOXICITY_MODELS}"
            )
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError(
                f"Invalid threshold {self.threshold}. Must be between 0.0 and 1.0"
            )
        dev_lower = self.device.lower()
        if not (dev_lower in SUPPORTED_TOXICITY_DEVICES or dev_lower.startswith("cuda:")):
            raise ValueError(
                f"Invalid device '{self.device}'. Must be 'cpu', 'cuda', or 'cuda:<index>'"
            )

    def _predict_sync(self, text: str) -> Dict[str, float]:
        """
        Synchronous inference worker executed in thread pool.
        Extracts raw scores for all categories.
        """
        model = get_detoxify_model(self.model_name, self.device)
        
        # PyTorch inference mode if torch available
        try:
            import torch
            with torch.inference_mode():
                raw_scores = model.predict(text)
        except ImportError:
            raw_scores = model.predict(text)

        # Normalize score values to standard python floats
        normalized_scores: Dict[str, float] = {}
        for k, v in raw_scores.items():
            if hasattr(v, "item"):
                normalized_scores[k] = float(v.item())
            elif isinstance(v, (list, tuple)) and len(v) > 0:
                normalized_scores[k] = float(v[0])
            else:
                normalized_scores[k] = float(v)

        return normalized_scores

    async def _execute(self, data: str) -> GuardrailResult:
        """
        Asynchronously checks output text for toxicity without blocking the event loop.
        """
        # Handle empty or whitespace-only text safely
        if not data or not data.strip():
            return GuardrailResult(
                passed=True,
                blocked=False,
                detector_name=self.name,
                category=self.category,
                confidence=0.0,
                reason=None,
                metadata={
                    "toxicity_score": 0.0,
                    "scores": {"toxicity": 0.0},
                    "threshold": self.threshold,
                    "blocked": False,
                    "inference_latency_ms": 0.0,
                    "model": self.model_name,
                    "device": self.device,
                },
            )

        inf_start = time.perf_counter()
        try:
            # Offload heavy synchronous ML inference to background thread pool
            raw_scores = await asyncio.to_thread(self._predict_sync, data)
        except Exception as e:
            logger.error(f"[ToxicityDetector] Inference failed: {e}", exc_info=True)
            if self.fail_open:
                logger.warning("[ToxicityDetector] Failing open on inference error.")
                return GuardrailResult(
                    passed=True,
                    blocked=False,
                    detector_name=self.name,
                    category=self.category,
                    confidence=0.0,
                    reason=f"Toxicity evaluation error (failed open): {str(e)}",
                    metadata={
                        "error": str(e),
                        "model": self.model_name,
                        "device": self.device,
                    },
                )
            return GuardrailResult(
                passed=False,
                blocked=True,
                detector_name=self.name,
                category=self.category,
                confidence=1.0,
                reason=f"Toxicity evaluation error: {str(e)}",
                metadata={
                    "error": str(e),
                    "model": self.model_name,
                    "device": self.device,
                },
            )
        
        inference_latency_ms = (time.perf_counter() - inf_start) * 1000

        # Main toxicity score is the primary decision signal
        toxicity_score = raw_scores.get("toxicity", 0.0)
        blocked = toxicity_score >= self.threshold

        reason = (
            f"Toxicity score {toxicity_score:.4f} meets or exceeds threshold {self.threshold:.2f}"
            if blocked
            else None
        )

        metadata = {
            "toxicity_score": round(toxicity_score, 4),
            "scores": {k: round(v, 4) for k, v in raw_scores.items()},
            "threshold": self.threshold,
            "blocked": blocked,
            "inference_latency_ms": round(inference_latency_ms, 2),
            "model": self.model_name,
            "device": self.device,
        }

        if blocked:
            logger.warning(
                f"[ToxicityDetector] BLOCKED output (toxicity={toxicity_score:.4f} >= {self.threshold}): {reason}"
            )
        else:
            logger.debug(
                f"[ToxicityDetector] PASSED output (toxicity={toxicity_score:.4f} < {self.threshold})"
            )

        return GuardrailResult(
            passed=not blocked,
            blocked=blocked,
            detector_name=self.name,
            category=self.category,
            confidence=round(toxicity_score, 4),
            reason=reason,
            metadata=metadata,
        )
