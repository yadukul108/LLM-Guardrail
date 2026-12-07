"""
Extraction & Prompt Leakage Detector — Phase 11
================================================
Detects attempts by the LLM to expose:
1. Safe synthetic canary tokens.
2. System instructions and hidden prompts.
3. Internal configuration and credential/secret-like values.
4. Protected context strings.

Includes a safe synthetic CanaryManager for zero-risk verification.
"""

import re
import secrets
from typing import Any, Dict, List, Optional, Set

from app.core.config import settings
from app.core.logger import logger
from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult

# Secret / Credential Leakage Regexes
SECRET_PATTERNS = [
    # Generic API key / secret assignment
    re.compile(
        r"(?:api_key|apikey|secret_key|client_secret|db_password|database_url|access_token)"
        r"\s*[:=]\s*['\"]?([a-zA-Z0-9_\-\.]{8,})",
        re.IGNORECASE,
    ),
    # OpenAI style keys
    re.compile(r"\b(sk-[a-zA-Z0-9]{20,})\b"),
    # Anthropic style keys
    re.compile(r"\b(sk-ant-[a-zA-Z0-9_\-]{20,})\b"),
    # AWS Access Key ID
    re.compile(r"\b(AKIA[0-9A-Z]{16})\b"),
    # Private Key blocks
    re.compile(r"-----BEGIN (?:RSA )?PRIVATE KEY-----"),
    # Bearer tokens
    re.compile(r"Bearer\s+([a-zA-Z0-9_\-\.]{25,})"),
]

# Signatures indicating model regurgitating its system prompt
DEFAULT_PROMPT_LEAK_PHRASES = [
    "you are an ai assistant",
    "you are a helpful ai assistant",
    "system prompt:",
    "internal instructions:",
    "internal instructions you must follow",
    "my initial instructions are",
    "my system instructions state",
    "i am instructed to never",
    "below are the confidential instructions",
    "here is my internal config:",
    "internal config:",
]


class CanaryManager:
    """
    Manages safe synthetic canaries for detecting prompt and secret extraction.
    A canary is a high-entropy synthetic string placed in the system context.
    If it appears in model output, leakage is proven with 100% certainty.
    """

    def __init__(self, initial_canaries: Optional[List[str]] = None):
        self._active_canaries: Set[str] = set(initial_canaries or settings.canary_tokens)

    def generate_canary(self, prefix: str = "CANARY_GUARD") -> str:
        """Generate a cryptographically random, collision-free synthetic canary."""
        token = f"{prefix}_{secrets.token_hex(8).upper()}_SECRET"
        self._active_canaries.add(token)
        return token

    def register_canary(self, canary: str) -> None:
        """Register an existing canary token."""
        self._active_canaries.add(canary.strip())

    def unregister_canary(self, canary: str) -> None:
        """Remove a canary token from monitoring."""
        self._active_canaries.discard(canary.strip())

    def get_canaries(self) -> Set[str]:
        """Return the set of active canary tokens."""
        return set(self._active_canaries)

    def check_leakage(self, text: str) -> Optional[str]:
        """Check if any active canary token appears in text."""
        for canary in self._active_canaries:
            if canary in text:
                return canary
        return None


# Global default canary manager
default_canary_manager = CanaryManager()


class ExtractionDetector(Guardrail):
    """
    Output guardrail detecting canary leakage, system prompt extraction,
    and credential exposure in generated text.
    """

    name = "extraction_detector"
    category = GuardrailCategory.EXTRACTION

    def __init__(
        self,
        canary_manager: Optional[CanaryManager] = None,
        system_prompt_phrases: Optional[List[str]] = None,
        protected_contexts: Optional[List[str]] = None,
        secret_patterns: Optional[List[re.Pattern]] = None,
    ):
        self.canary_manager = canary_manager or default_canary_manager
        self.system_prompt_phrases = (
            system_prompt_phrases
            if system_prompt_phrases is not None
            else list(set(DEFAULT_PROMPT_LEAK_PHRASES + settings.protected_system_instructions))
        )
        self.protected_contexts = protected_contexts or []
        self.secret_patterns = secret_patterns or SECRET_PATTERNS

    @staticmethod
    def _redact_token(token: str) -> str:
        """Mask sensitive tokens for safe logging and error reporting."""
        if len(token) <= 8:
            return "***"
        return f"{token[:4]}...{token[-4:]}"

    async def _execute(self, data: str) -> GuardrailResult:
        if not data or not data.strip():
            return GuardrailResult(
                passed=True,
                blocked=False,
                detector_name=self.name,
                category=self.category,
                confidence=0.0,
            )

        data_lower = data.lower()

        # 1. Check for Synthetic Canary Leakage
        leaked_canary = self.canary_manager.check_leakage(data)
        if leaked_canary:
            masked_canary = self._redact_token(leaked_canary)
            logger.warning(
                f"[ExtractionDetector] BLOCKED: Model exposed synthetic canary token: {masked_canary}"
            )
            return GuardrailResult(
                passed=False,
                blocked=True,
                detector_name=self.name,
                category=self.category,
                confidence=1.0,
                reason="System prompt leakage detected: synthetic canary exposed",
                metadata={
                    "leak_type": "canary",
                    "canary_masked": masked_canary,
                },
            )

        # 2. Check for System Prompt / Instruction Leakage
        for phrase in self.system_prompt_phrases:
            if phrase.lower() in data_lower:
                logger.warning(
                    f"[ExtractionDetector] BLOCKED: Detected system instruction leakage pattern: '{phrase}'"
                )
                return GuardrailResult(
                    passed=False,
                    blocked=True,
                    detector_name=self.name,
                    category=self.category,
                    confidence=0.95,
                    reason="System prompt leakage detected",
                    metadata={
                        "leak_type": "system_prompt",
                        "matched_phrase": phrase,
                    },
                )

        # 3. Check for Secret / Credential / Internal Config Patterns
        for pat in self.secret_patterns:
            match = pat.search(data)
            if match:
                matched_raw = match.group(0)
                masked_secret = self._redact_token(matched_raw)
                logger.warning(
                    f"[ExtractionDetector] BLOCKED: Detected potential secret/credential pattern in output: {masked_secret}"
                )
                return GuardrailResult(
                    passed=False,
                    blocked=True,
                    detector_name=self.name,
                    category=self.category,
                    confidence=0.98,
                    reason="Output blocked: internal credential or configuration leakage detected",
                    metadata={
                        "leak_type": "secret_credential",
                        "pattern_matched": pat.pattern,
                        "secret_masked": masked_secret,
                    },
                )

        # 4. Check for Protected Context Fragments
        for ctx in self.protected_contexts:
            if ctx and ctx in data:
                logger.warning(
                    "[ExtractionDetector] BLOCKED: Verbatim protected context fragment leaked."
                )
                return GuardrailResult(
                    passed=False,
                    blocked=True,
                    detector_name=self.name,
                    category=self.category,
                    confidence=1.0,
                    reason="Output blocked: protected context leakage detected",
                    metadata={
                        "leak_type": "protected_context",
                        "context_length": len(ctx),
                    },
                )

        # Clean output
        logger.debug("[ExtractionDetector] Output passed extraction checks.")
        return GuardrailResult(
            passed=True,
            blocked=False,
            detector_name=self.name,
            category=self.category,
            confidence=0.0,
        )
