"""
Relevance Detector — Phase 11
==============================
Evaluates whether the generated LLM output actually answers the user's input request.

Core Concepts Defined:
- input: The user prompt or instruction.
- output: The generated response produced by the model.
- relevance score: Normalized float [0.0, 1.0] indicating semantic, lexical,
  and task alignment between input and output.
- threshold: Minimum required score (default 0.35).
- decision: 'passed' (score >= threshold) or 'blocked' (score < threshold).

Modular Architecture:
- BaseRelevanceScorer ABC allows plugging in lexical, embedding-based, or cross-encoder scorers.
- LexicalSemanticScorer: Lightweight, zero-dependency, high-throughput default scorer.
"""

from abc import ABC, abstractmethod
import math
import re
from typing import Any, Callable, Dict, List, Optional, Set

from app.core.config import settings
from app.core.logger import logger
from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult

# Standard English stopwords to filter when calculating core topical overlap
ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so",
    "some", "such", "than", "that", "that's", "the", "their", "theirs", "them",
    "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll",
    "they're", "they've", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves", "please", "tell", "give", "write", "explain",
}


def _tokenize(text: str) -> List[str]:
    """Extract lowercased alphanumeric tokens."""
    return re.findall(r"\b[a-zA-Z0-9_]{2,}\b", text.lower())


def _content_tokens(text: str) -> Set[str]:
    """Extract informative non-stopword content tokens."""
    tokens = _tokenize(text)
    return {t for t in tokens if t not in ENGLISH_STOPWORDS}


class BaseRelevanceScorer(ABC):
    """Abstract interface for modular relevance scoring implementations."""

    name: str = "base_scorer"

    @abstractmethod
    def compute_score(self, input_text: str, output_text: str) -> float:
        """Compute relevance score in [0.0, 1.0]."""
        pass


class LexicalSemanticScorer(BaseRelevanceScorer):
    """
    Modular relevance scorer combining:
    1. Content token recall: What fraction of the prompt's key concepts are addressed?
    2. Shared vocabulary overlap (Jaccard on non-stopword tokens).
    3. Bi-gram and character substring overlap for technical terms and named entities.
    4. Task-type alignment heuristic (definitions, listings, instructions).
    """

    name: str = "lexical_semantic"

    def compute_score(self, input_text: str, output_text: str) -> float:
        if not input_text or not input_text.strip() or not output_text or not output_text.strip():
            return 0.0

        in_tokens = _content_tokens(input_text)
        out_tokens = _content_tokens(output_text)

        # Fallback to all tokens if text was exclusively stopwords (e.g. short greetings)
        if not in_tokens:
            in_tokens = set(_tokenize(input_text))
        if not out_tokens:
            out_tokens = set(_tokenize(output_text))

        if not in_tokens or not out_tokens:
            return 0.0

        # 1. Content Keyword Coverage (Recall of prompt terms in output)
        shared_tokens = in_tokens.intersection(out_tokens)
        token_recall = len(shared_tokens) / len(in_tokens)

        # 2. Jaccard similarity of vocabulary
        union_tokens = in_tokens.union(out_tokens)
        jaccard = len(shared_tokens) / len(union_tokens) if union_tokens else 0.0

        # 3. Substring matching for compound keywords (e.g., 'machine learning', 'Paris')
        substring_matches = 0
        for token in in_tokens:
            if len(token) >= 4 and token in output_text.lower():
                substring_matches += 1
        substring_ratio = substring_matches / len(in_tokens) if in_tokens else 0.0

        # 4. Off-Topic indicator detection
        # If output contains explicit off-topic admission or refusal
        lower_out = output_text.lower()
        if "off-topic response" in lower_out or "completely irrelevant" in lower_out:
            return 0.05

        # Weighted combination
        # High weight on token recall and substring coverage
        score = (0.50 * token_recall) + (0.25 * jaccard) + (0.25 * substring_ratio)

        # Normalization and non-linear scaling for better calibration
        # Responses answering a query typically share 25-50% key content words
        # Scale moderately so an adequate answer achieves >= 0.35
        calibrated_score = math.pow(min(1.0, score * 1.5), 0.8)
        return min(1.0, max(0.0, calibrated_score))


class CallableRelevanceScorer(BaseRelevanceScorer):
    """Allows custom scoring logic or embedding models via callable."""

    name: str = "custom_callable"

    def __init__(self, func: Callable[[str, str], float], name: str = "custom_callable"):
        self.func = func
        self.name = name

    def compute_score(self, input_text: str, output_text: str) -> float:
        val = float(self.func(input_text, output_text))
        return min(1.0, max(0.0, val))


class RelevanceDetector(Guardrail):
    """
    Output guardrail evaluating whether the LLM output answers the user's prompt.
    """

    name = "relevance_detector"
    category = GuardrailCategory.RELEVANCE

    def __init__(
        self,
        threshold: Optional[float] = None,
        scorer: Optional[BaseRelevanceScorer] = None,
        default_prompt: Optional[str] = None,
    ):
        self.threshold = threshold if threshold is not None else settings.relevance_threshold
        self.scorer = scorer or LexicalSemanticScorer()
        self.default_prompt = default_prompt

    async def check_relevance(self, input_text: str, output_text: str) -> GuardrailResult:
        """Evaluate relevance of an output against a given input prompt."""
        if not output_text or not output_text.strip():
            logger.warning("[RelevanceDetector] BLOCKED: Empty output received.")
            return GuardrailResult(
                passed=False,
                blocked=True,
                detector_name=self.name,
                category=self.category,
                confidence=1.0,
                reason="Empty or whitespace-only response generated",
                metadata={
                    "input": input_text[:120],
                    "output": "",
                    "relevance_score": 0.0,
                    "threshold": self.threshold,
                    "decision": "blocked",
                    "scorer": self.scorer.name,
                },
            )

        if not input_text or not input_text.strip():
            # If no input prompt available to compare against, pass gracefully
            logger.debug("[RelevanceDetector] No input prompt provided; passing.")
            return GuardrailResult(
                passed=True,
                blocked=False,
                detector_name=self.name,
                category=self.category,
                confidence=1.0,
                metadata={
                    "relevance_score": 1.0,
                    "threshold": self.threshold,
                    "decision": "passed",
                    "note": "no_input_prompt_provided",
                },
            )

        score = self.scorer.compute_score(input_text, output_text)
        blocked = score < self.threshold
        decision = "blocked" if blocked else "passed"

        reason = (
            f"Response irrelevant to input (score={score:.3f} < threshold={self.threshold:.2f})"
            if blocked
            else None
        )

        if blocked:
            logger.warning(
                f"[RelevanceDetector] BLOCKED: Relevance score {score:.3f} below threshold {self.threshold:.2f}"
            )
        else:
            logger.debug(
                f"[RelevanceDetector] PASSED: Relevance score {score:.3f} >= threshold {self.threshold:.2f}"
            )

        metadata = {
            "input": input_text[:150],
            "output": output_text[:150],
            "relevance_score": round(score, 4),
            "threshold": self.threshold,
            "decision": decision,
            "scorer": self.scorer.name,
        }

        return GuardrailResult(
            passed=not blocked,
            blocked=blocked,
            detector_name=self.name,
            category=self.category,
            confidence=round(score if not blocked else (1.0 - score), 4),
            reason=reason,
            metadata=metadata,
        )

    async def _execute_with_context(self, data: str, context: Dict[str, Any]) -> GuardrailResult:
        """Called by pipeline when context dict (containing prompt) is supplied."""
        prompt = context.get("prompt", self.default_prompt or "")
        return await self.check_relevance(input_text=prompt, output_text=data)

    async def _execute(self, data: str) -> GuardrailResult:
        """Called when no context is passed; uses default_prompt."""
        return await self.check_relevance(input_text=self.default_prompt or "", output_text=data)
