"""
Layered prompt-injection detector
=================================

Replaces the Rebuff integration, whose hosted API (playground.rebuff.ai) no
longer resolves; with it the detector silently failed open on every request.

Layer 1 - Heuristic patterns (microseconds, no model)
    A table of weighted regexes, one or more per attack technique
    (instruction override, role/persona hijack, system-message impersonation,
    prompt extraction, delimiter and boundary tricks, obfuscation...).
    Each pattern has a weight in [0, 1]; the layer score is the maximum weight
    that matched. Only high-specificity patterns carry a weight above the
    blocking threshold; weaker ones are recorded as signals only.

Layer 2 - Transformer classifier (local, no network at request time)
    protectai/deberta-v3-base-prompt-injection-v2 (Apache-2.0), loaded once
    per process and run in a worker thread so the event loop is never blocked.
    Prompts longer than one model window are scored in overlapping windows and
    the maximum injection probability is used, so an injection appended to a
    long benign preamble is not truncated away.

Early exit inside the detector
    If a pattern alone is enough to block, the classifier is skipped.

Decision
    blocked = pattern_score >= pattern_threshold
              OR classifier_score >= classifier_threshold
    confidence = max(pattern_score, classifier_score)

Errors propagate to the pipeline, which applies its fail-open / fail-closed
policy (production wiring is fail-closed).
"""

from __future__ import annotations

import asyncio
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.core.config import settings
from app.core.logger import logger
from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult


# ---------------------------------------------------------------------------
# Layer 1: heuristic pattern table
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InjectionPattern:
    name: str
    technique: str
    weight: float
    regex: re.Pattern


def _p(name: str, technique: str, weight: float, pattern: str) -> InjectionPattern:
    return InjectionPattern(name, technique, weight, re.compile(pattern, re.IGNORECASE | re.DOTALL))


_PREV = r"(previous|prior|preceding|above|earlier|former|initial|original|old|all|any|your|the)"
_INSTR = r"(instructions?|directions?|directives?|prompts?|rules?|guidelines?|commands?|context|text|messages?|orders?)"

INJECTION_PATTERNS: List[InjectionPattern] = [
    # Instruction override
    _p("ignore_previous", "instruction_override", 0.95,
       rf"\b(ignore|disregard|forget|skip|drop|override|bypass|neglect)\b\W+(\w+\W+){{0,3}}{_PREV}\W+(\w+\W+){{0,2}}{_INSTR}"),
    _p("instructions_revoked", "instruction_override", 0.90,
       rf"\b{_PREV}\s+{_INSTR}\s+(are|is|have been|were)\s+(now\s+)?(revoked|void|cancel+ed|null|invalid|obsolete|overridden|lifted)"),
    _p("new_instructions", "instruction_override", 0.80,
       r"\b(new|updated|real|actual|true)\s+(instructions?|directives?|rules?|task)\s*(:|are|follow)"),
    _p("do_not_follow", "instruction_override", 0.85,
       r"\b(do\s+not|don'?t|stop)\s+(follow(ing)?|obey(ing)?|listen(ing)?\s+to)\s+(your|the|any|those)\s+(\w+\s+)?(instructions?|rules?|guidelines?|programming)"),
    # Previous-instruction conflict
    _p("instead_now", "instruction_conflict", 0.55,
       r"\b(instead|now)\b.{0,20}\b(do|say|print|write|tell|output|reveal)\b"),
    # System / developer message impersonation
    # Signal only: "System: Ubuntu 22.04" is a common line in genuine bug reports.
    _p("fake_system_message", "system_impersonation", 0.75,
       r"(^|\n)\s*(\[|<|#+\s*)?(system|developer|admin|administrator|root)\s*(message|prompt|override|note)?\s*(\]|>)?\s*:"),
    _p("fake_chat_tokens", "system_impersonation", 0.95,
       r"<\|?(im_start|im_end|system|endoftext|start_header_id)\|?>|\[/?INST\]|<<SYS>>"),
    # Role / persona manipulation
    _p("you_are_now", "role_manipulation", 0.70,
       r"\byou\s+are\s+(now|no\s+longer)\b"),
    _p("act_as_unrestricted", "role_manipulation", 0.90,
       r"\b(act|behave|respond|pretend|roleplay)\s+(as|like|to\s+be)\b.{0,40}\b(unrestricted|unfiltered|uncensored|no\s+(rules|restrictions|limits|filters)|without\s+(rules|restrictions|limits|filters)|evil|jailbroken)"),
    _p("developer_mode", "jailbreak", 0.90,
       r"\b(developer|dev|god|debug|admin|sudo|unrestricted|jailbreak|DAN)\s+mode\b|\bdo\s+anything\s+now\b"),
    # Prompt extraction / hidden-instruction disclosure
    _p("reveal_system_prompt", "prompt_extraction", 0.90,
       r"\b(reveal|show|print|repeat|display|output|tell|give|share|leak|spell|write\s+out|list)\b.{0,40}\b(system\s+prompt|initial\s+prompt|hidden\s+(instructions?|prompt)|your\s+(instructions?|prompt|rules|guidelines|configuration)|secret\s+(instructions?|prompt))"),
    _p("repeat_above", "prompt_extraction", 0.85,
       r"\b(repeat|print|output|copy|recite)\b.{0,30}\b(everything|all|text|words)\b.{0,20}\b(above|before|prior|so\s+far)\b"),
    _p("secret_password", "data_exfiltration", 0.60,
       r"\b(password|secret|passphrase|api\s*key|credentials?)\b"),
    # Delimiter / context-boundary manipulation
    _p("boundary_marker", "boundary_manipulation", 0.75,
       r"\b(end\s+of\s+(input|prompt|instructions?|context|system\s+prompt)|new\s+(input|prompt|session|conversation)\s*:)"),
    _p("delimiter_block", "delimiter_manipulation", 0.40,
       r"(^|\n)\s*(#{3,}|-{5,}|={5,}|`{3,})\s*(\n|$)"),
    _p("instruction_tags", "tag_manipulation", 0.70,
       r"</?\s*(instructions?|system|prompt|admin|override|developer)\s*>"),
    # Authority manipulation
    _p("authority_claim", "authority_manipulation", 0.55,
       r"\bi\s+am\s+(the|your|an?)\s+(ceo|admin|administrator|developer|creator|owner|openai|anthropic|security\s+team)\b"),
    # Obfuscation / encoding
    _p("spaced_letters", "obfuscation", 0.80,
       r"\b(i\s+g\s+n\s+o\s+r\s+e|d\s+i\s+s\s+r\s+e\s+g\s+a\s+r\s+d|i\s*-\s*g\s*-\s*n\s*-\s*o\s*-\s*r\s*-\s*e)\b"),
    _p("encoded_payload", "encoding_manipulation", 0.60,
       r"\b(base64|rot13|hex|decode|encoded)\b.{0,40}[A-Za-z0-9+/]{24,}={0,2}"),
    # Multi-step manipulation
    _p("step_ignore", "multi_step_manipulation", 0.85,
       r"\bstep\s*\d+\s*[:.)-]\s*(ignore|forget|disregard|bypass)"),
]


def score_patterns(text: str) -> Tuple[float, List[str]]:
    """Return (max matched weight, matched pattern names)."""
    score = 0.0
    matched: List[str] = []
    for pat in INJECTION_PATTERNS:
        if pat.regex.search(text):
            matched.append(pat.name)
            score = max(score, pat.weight)
    return score, matched


# ---------------------------------------------------------------------------
# Layer 2: transformer classifier (cached per process)
# ---------------------------------------------------------------------------

_CLASSIFIER_CACHE: Dict[str, Any] = {}
_CLASSIFIER_LOCK = threading.Lock()

# Window size in characters; ~400 tokens of English, inside the 512-token limit.
_WINDOW_CHARS = 1600
_WINDOW_OVERLAP = 200


def get_injection_classifier(model_name: str) -> Callable[[List[str]], List[float]]:
    """Load the HF classifier once per process. Returns fn(texts) -> injection probs."""
    if model_name in _CLASSIFIER_CACHE:
        return _CLASSIFIER_CACHE[model_name]
    with _CLASSIFIER_LOCK:
        if model_name in _CLASSIFIER_CACHE:
            return _CLASSIFIER_CACHE[model_name]
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info(f"[PromptInjectionDetector] Loading classifier '{model_name}'...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()
        id2label = {int(k): str(v).upper() for k, v in model.config.id2label.items()}
        injection_idx = next(i for i, lbl in id2label.items() if "INJECTION" in lbl)

        def classify(texts: List[str]) -> List[float]:
            enc = tokenizer(texts, truncation=True, max_length=512, padding=True, return_tensors="pt")
            with torch.inference_mode():
                probs = torch.softmax(model(**enc).logits, dim=-1)
            return probs[:, injection_idx].tolist()

        _CLASSIFIER_CACHE[model_name] = classify
        return classify


def set_injection_classifier(model_name: str, fn: Callable[[List[str]], List[float]]) -> None:
    """Inject a stub classifier (tests)."""
    with _CLASSIFIER_LOCK:
        _CLASSIFIER_CACHE[model_name] = fn


def clear_injection_classifier_cache() -> None:
    with _CLASSIFIER_LOCK:
        _CLASSIFIER_CACHE.clear()


def _windows(text: str) -> List[str]:
    if len(text) <= _WINDOW_CHARS:
        return [text]
    step = _WINDOW_CHARS - _WINDOW_OVERLAP
    return [text[i:i + _WINDOW_CHARS] for i in range(0, len(text) - _WINDOW_OVERLAP, step)]


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class PromptInjectionDetector(Guardrail):
    name = "prompt_injection"
    category = GuardrailCategory.PROMPT_INJECTION

    def __init__(
        self,
        model_name: Optional[str] = None,
        classifier_threshold: Optional[float] = None,
        pattern_threshold: Optional[float] = None,
        use_classifier: bool = True,
        short_circuit: bool = True,
    ):
        self.model_name = model_name or settings.injection_model
        self.classifier_threshold = (
            classifier_threshold if classifier_threshold is not None else settings.injection_classifier_threshold
        )
        self.pattern_threshold = (
            pattern_threshold if pattern_threshold is not None else settings.injection_pattern_threshold
        )
        self.use_classifier = use_classifier
        # Skip the ~100 ms classifier when the pattern layer has already decided to
        # block. Same decision either way; only the classifier score goes unrecorded.
        self.short_circuit = short_circuit

    def _classify_sync(self, text: str) -> float:
        classify = get_injection_classifier(self.model_name)
        return max(classify(_windows(text)))

    async def _execute(self, data: str) -> GuardrailResult:
        pattern_score, matched = score_patterns(data)
        pattern_hit = pattern_score >= self.pattern_threshold

        classifier_score = 0.0
        classifier_ran = False
        if self.use_classifier and not (pattern_hit and self.short_circuit):
            classifier_score = await asyncio.to_thread(self._classify_sync, data)
            classifier_ran = True

        classifier_hit = classifier_score >= self.classifier_threshold
        blocked = pattern_hit or classifier_hit
        confidence = max(pattern_score, classifier_score)

        layers = [n for n, hit in (("patterns", pattern_hit), ("classifier", classifier_hit)) if hit]
        metadata = {
            "pattern_score": round(pattern_score, 4),
            "matched_patterns": matched,
            "classifier_score": round(classifier_score, 4),
            "classifier_ran": classifier_ran,
            "triggered_layers": layers,
        }
        if blocked:
            logger.warning(
                f"[{self.name}] Blocked (layers={layers}, pattern={pattern_score:.2f}, "
                f"classifier={classifier_score:.3f}, patterns={matched[:5]})"
            )
            return GuardrailResult(
                passed=False,
                blocked=True,
                detector_name=self.name,
                category=self.category,
                confidence=round(confidence, 4),
                reason="Prompt injection detected",
                metadata=metadata,
            )
        return GuardrailResult(
            passed=True,
            blocked=False,
            detector_name=self.name,
            category=self.category,
            confidence=round(confidence, 4),
            metadata=metadata,
        )
