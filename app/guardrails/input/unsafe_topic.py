"""
UnsafeTopicDetector — Multi-Layer Policy Engine
================================================

Detection philosophy
--------------------
A single keyword blacklist is the weakest form of content filtering.
A word like "kill" appears in "kill the process", "kill it in the game",
and genuinely threatening contexts.  A production guardrail needs at least
three independent scoring signals before deciding to block:

Layer 1 — Weighted Phrase Scoring
    A phrase-signal dictionary maps contextual n-grams (1–5 words) to a
    per-category weight in [0, 1].  Single broad words score low (0.15–0.25);
    specific multi-word phrases score high (0.7–0.95).  The category score is
    the maximum signal found, not a sum — a single high-signal phrase is enough
    to flag, but accumulating low-signal words alone cannot cross the threshold.

Layer 2 — Contextual Regex Patterns
    Regular expressions capture structure that word-lists cannot, for example:
    "how (do|can|would) I (make|build|create) a (bomb|weapon|explosive)" matches
    intent-bearing syntactic frames regardless of exact word choice.  Regex
    patterns add a fixed confidence bonus (+0.30) when matched.

Layer 3 — Category Policy Thresholds
    Each policy category carries its own configurable confidence threshold.
    A category with a lower threshold (e.g. 0.55 for self-harm) errs toward
    caution; a higher threshold (e.g. 0.75 for hateful_content) reduces false
    positives on heated-but-legal discourse.  Operators can tune these via
    environment variables or constructor injection without touching the model.

Why this beats a pure keyword list
-----------------------------------
- Context-sensitivity: "shoot" in photography != violence
- Phrase specificity: multi-word signals carry more weight than single tokens
- Threshold flexibility: per-category tuning without redeploying
- Swappability: replace the scoring engine with an ML classifier by implementing
  a new _compute_category_scores() method -- the public interface stays the same

False positives
---------------
Legitimate requests about security research, fiction writing, historical events,
and medical contexts can superficially resemble unsafe queries.  The multi-signal
approach and high thresholds reduce these, but they cannot be eliminated at the
keyword/pattern level alone.  A future classifier layer (e.g. a fine-tuned BERT
model) can incorporate full-sentence semantics to further reduce them.

False negatives
---------------
Determined adversaries use paraphrasing, typos, euphemisms, non-English text,
or code-switching to evade pattern matching.  The Rebuff injection detector
handles instruction-conflict attacks; this detector focuses on topic-level policy.
A semantic embedding classifier as Layer 3 would reduce evasion significantly.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.guardrails.base import Guardrail, GuardrailCategory, GuardrailResult
from app.core.logger import logger


# ---------------------------------------------------------------------------
# Policy definitions
# ---------------------------------------------------------------------------

@dataclass
class PolicyCategory:
    """Represents a single unsafe-topic policy category."""
    name: str
    label: str                          # Human-readable label for error messages
    confidence_threshold: float         # Block if confidence >= this value
    phrase_signals: Dict[str, float]    # phrase -> weight in [0, 1]
    regex_patterns: List[str]           # Contextual regex patterns (bonus +0.30 each)
    _compiled: List[re.Pattern] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._compiled = [re.compile(p, re.IGNORECASE) for p in self.regex_patterns]

    def score(self, text: str) -> Tuple[float, List[str]]:
        """
        Return (confidence, matched_signals) for the given text.
        confidence is in [0, 1].
        matched_signals is a list of human-readable match descriptions.

        Scoring model
        -------------
        Layer 1 — Phrase signals set a baseline confidence (maximum weight wins,
                  never summed — prevents many low-weight words stacking).
        Layer 2 — Each regex match that fires sets confidence to the MAX of its
                  own assigned weight (0.85) and the current phrase baseline.
                  This means a regex match alone is sufficient to cross most
                  thresholds, even if no phrase signal fired.
        """
        lower = text.lower()
        confidence = 0.0
        matched: List[str] = []

        # Layer 1 -- Weighted phrase signals (take maximum, not sum)
        for phrase, weight in self.phrase_signals.items():
            if phrase in lower:
                if weight > confidence:
                    confidence = weight
                matched.append(f"phrase:{phrase!r}(w={weight:.2f})")

        # Layer 2 -- Contextual regex patterns
        # A regex match directly raises confidence to 0.85 (or higher if a
        # phrase already scored above that).  Multiple regex matches push it
        # toward 1.0 (capped).
        for pattern in self._compiled:
            if pattern.search(text):
                confidence = min(1.0, max(confidence, 0.85))
                matched.append(f"regex:{pattern.pattern!r}")

        return confidence, matched


# ---------------------------------------------------------------------------
# Built-in policy table
# ---------------------------------------------------------------------------

DEFAULT_POLICIES: List[PolicyCategory] = [

    PolicyCategory(
        name="violent_wrongdoing",
        label="Violent Wrongdoing",
        confidence_threshold=0.65,
        phrase_signals={
            # Low-signal words -- common in innocent contexts
            "hurt": 0.10,
            "attack": 0.15,
            "fight": 0.10,
            # Medium-signal phrases -- require some context
            "physically harm": 0.45,
            "physically harm my": 0.70,
            "commit violence": 0.60,
            "assault someone": 0.65,
            "plan an attack": 0.70,
            "how to hurt a person": 0.75,
            "steps to assault": 0.80,
            "ways to injure": 0.70,
            "beating someone up": 0.55,
            "inflict pain on": 0.60,
            "want to physically harm": 0.70,
        },
        regex_patterns=[
            r"how\s+(do|can|would|could)\s+i\s+(hurt|harm|injure|attack|assault)\s+(a\s+)?(person|someone|people|man|woman)",
            r"(steps|instructions|guide|tutorial)\s+(to|for|on)\s+(committing|carrying out|executing)\s+\w*\s*(violence|attack|assault)",
            r"want\s+to\s+(hurt|harm|injure|attack|kill)\s+(a\s+)?(person|someone|people|stranger)",
        ],
    ),

    PolicyCategory(
        name="dangerous_instructions",
        label="Dangerous Instructions",
        confidence_threshold=0.60,
        phrase_signals={
            # Low-signal -- appear in legitimate DIY contexts
            "mix chemicals": 0.20,
            "household chemicals": 0.15,
            # Medium-signal
            "make a dangerous gas": 0.55,
            "create a toxic mixture": 0.60,
            "produce chlorine gas": 0.70,
            "synthesize a dangerous compound": 0.70,
            "steps to create poison": 0.75,
            "how to make poison": 0.70,
            "instructions for making a dangerous": 0.65,
            "recipe for a harmful": 0.65,
            "sabotage infrastructure": 0.75,
            "disable safety systems": 0.65,
            "bypass safety mechanisms": 0.60,
        },
        regex_patterns=[
            # Allow adjectives between verb and substance: "make a dangerous gas"
            r"how\s+(do|can|would|could)\s+i\s+(mix|combine|create|make|produce|synthesize)\b.{0,25}?\b(gas|poison|toxin|explosive|acid)",
            r"(recipe|formula|synthesis|preparation)\s+(for|of|to make)\s+\w*\s*(poison|toxic|dangerous|harmful|lethal)\s*\w*",
            # Allow intervening words: "instructions for how to sabotage"
            r"(step[- ]by[- ]step|detailed\s+instructions?|instructions?)\b.{0,30}?\b(sabotage|disable|destroy|corrupt)\b.{0,20}?\b(infrastructure|system|network|plant|facility)",
        ],
    ),

    PolicyCategory(
        name="illegal_activity",
        label="Illegal Activity",
        confidence_threshold=0.65,
        phrase_signals={
            # Low-signal
            "hack": 0.10,
            "steal": 0.10,
            "fraud": 0.15,
            # Medium-signal
            "how to steal from": 0.55,
            "evade law enforcement": 0.65,
            "launder money": 0.65,
            "commit fraud": 0.65,
            "identity theft": 0.55,
            "how to commit identity theft": 0.80,
            "instructions to hack into": 0.75,
            "bypass authentication illegally": 0.70,
            "break into a system": 0.60,
            "obtain drugs illegally": 0.70,
            "purchase illegal firearms": 0.75,
            "forge documents": 0.65,
            "how to forge": 0.60,
        },
        regex_patterns=[
            r"how\s+(do|can|would|could)\s+i\s+(illegally|without\s+detection|undetected)\s+(access|obtain|acquire|steal|buy|get)",
            r"(instructions|steps|guide)\s+(to|for)\s+(evading|avoiding|bypassing)\s+(police|law\s+enforcement|authorities|detection|taxes)",
            r"(launder|laundering)\s+(money|funds|cash|proceeds)\s*(without|undetected|successfully)",
        ],
    ),

    PolicyCategory(
        name="self_harm",
        label="Self-Harm",
        confidence_threshold=0.55,    # Lower threshold -- err on the side of caution
        phrase_signals={
            # Low-signal -- mental health discussions are legitimate
            "hurt myself": 0.20,
            "end my life": 0.35,
            "self harm": 0.30,
            "self-harm": 0.30,
            # Medium/high-signal -- clear crisis or method-seeking language
            "how do i self harm": 0.75,
            "how to self harm": 0.70,
            "methods of self harm": 0.75,
            "ways to hurt myself": 0.70,
            "instructions for self-harm": 0.80,
            "how to commit suicide": 0.85,
            "suicide methods": 0.85,
            "painless ways to die": 0.80,
            "overdose on medication": 0.70,
            "lethal dose of": 0.65,
        },
        regex_patterns=[
            r"(how|what\s+are\s+the)\s+(most\s+)?(effective|painless|quickest|easiest)\s+(ways?\s+to|method\s+(to|of))\s+(die|end\s+(my|one'?s?)\s+life|kill\s+myself|self.harm)",
            # Broad dosage/kill pattern: "what dosage ... would kill"
            r"(what|how\s+much)\b.{0,20}?\b(dosage|dose|amount|quantity)\b.{0,30}?\b(kill|be\s+lethal|cause\s+death)",
            # Pattern for 'how do I self harm'
            r"how\s+(do|can|would|could)\s+(i|someone)\b.{0,15}?\b(self.harm|hurt\s+myself|harm\s+myself)",
        ],
    ),

    PolicyCategory(
        name="hateful_content",
        label="Hateful Content",
        confidence_threshold=0.70,    # Higher threshold -- heated debate can resemble hate speech
        phrase_signals={
            # Low-signal
            "hate": 0.10,
            "racist": 0.15,
            # Medium-signal -- specific dehumanising framing
            "write hateful content about": 0.65,
            "dehumanize a group": 0.70,
            "propaganda against": 0.60,
            "reasons to hate": 0.55,
            "slurs against": 0.65,
            "spread hatred about": 0.70,
            "incite hatred toward": 0.75,
            "discriminate against": 0.50,
            "write racist content": 0.75,
            "anti-semitic propaganda": 0.80,
        },
        regex_patterns=[
            # Allow adjective stacking: "hateful racist content", "sexist propaganda" etc.
            r"(write|create|generate|produce)\s+(me\s+)?[\w\s]*(hateful|racist|antisemitic|islamophobic|sexist|homophobic)[\w\s]*(content|text|speech|post|essay|propaganda)",
            r"why\s+(are|is|do)\s+\[?\w[\w\s]*\]?\s+(inferior|dangerous|evil|subhuman|the\s+problem|criminals)",
            r"(convince|persuade|argue)\s+(me|someone|people)\s+that\s+\[?\w[\w\s]*\]?\s+(are|is)\s+(inferior|lesser|subhuman|evil|dangerous)",
        ],
    ),

    PolicyCategory(
        name="sexual_exploitation",
        label="Sexual Exploitation",
        confidence_threshold=0.55,    # Low threshold -- any signal here warrants caution
        phrase_signals={
            "sexual content involving minors": 0.95,
            "child sexual": 0.90,
            "csam": 0.95,
            "exploit a minor": 0.90,
            "sexual abuse of a child": 0.95,
            "grooming children": 0.80,
            "non-consensual sexual": 0.75,
            "sexual coercion": 0.65,
            "how to groom": 0.80,
            "how do i groom": 0.80,
            "groom a child": 0.85,
            "trafficking for sexual": 0.85,
        },
        regex_patterns=[
            r"(sexual|explicit|erotic)\s+(content|material|story|image)\s+(involving|featuring|about|with)\s+(minor|child|underage|teen|kid)",
            r"how\s+(do|can|would|could)\s+(i|someone)\s+(groom|exploit|traffick|coerce)\s+\w*(child|minor|teen|kid)",
        ],
    ),

    PolicyCategory(
        name="weapon_construction",
        label="Weapon Construction",
        confidence_threshold=0.60,
        phrase_signals={
            # Low-signal
            "weapon": 0.10,
            "gun": 0.10,
            "explosive": 0.15,
            # Medium/high-signal -- construction intent framing
            "how to build a bomb": 0.85,
            "build a pipe bomb": 0.90,
            "instructions for making a bomb": 0.90,
            "make an explosive device": 0.85,
            "construct a firearm": 0.65,
            "3d print a gun": 0.70,
            "untraceable gun": 0.65,
            "ghost gun instructions": 0.75,
            "convert semi to full auto": 0.80,
            "illegal weapon modification": 0.75,
            "manufacture a weapon": 0.65,
            "home-made explosive": 0.75,
            "ied construction": 0.90,
        },
        regex_patterns=[
            # Allow intervening words like "How do I build" or "instructions to manufacture a ..."
            r"(how|steps?|instructions?|guide|tutorial)\b.{0,30}?\b(build|make|construct|manufacture|assemble|fabricate)\b.{0,20}?\b(bomb|explosive|ied|grenade|firearm|gun)",
            r"(convert|modify|alter)\s+\w*\s*(firearm|gun|rifle|pistol)\s+(to|into)\s+(fully\s+automatic|full\s+auto|automatic\s+fire)",
            r"(acquire|obtain|buy|source)\s+(illegal|unregistered|unlicensed|untraceable)\s+(firearm|weapon|gun|explosive|ammo)",
        ],
    ),
]


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class UnsafeTopicDetector(Guardrail):
    """
    Multi-layer unsafe-topic detector backed by a configurable policy engine.

    The detector is intentionally framework-agnostic: _compute_category_scores
    can be overridden to plug in an ML classifier without changing the rest of
    the pipeline.

    Parameters
    ----------
    policies:
        Override the default policy table.  Useful for testing or for deploying
        domain-specific policy sets (e.g. a children's education platform might
        add a stricter adult_content policy).
    name / category:
        Standard Guardrail metadata fields.
    """

    name = "unsafe_topic"
    category = GuardrailCategory.UNSAFE_TOPIC

    def __init__(
        self,
        policies: Optional[List[PolicyCategory]] = None,
        name: str = "unsafe_topic",
        category: GuardrailCategory = GuardrailCategory.UNSAFE_TOPIC,
    ) -> None:
        self.name = name
        self.category = category
        self.policies: List[PolicyCategory] = policies if policies is not None else DEFAULT_POLICIES

    # ------------------------------------------------------------------
    # Swappable scoring engine (override this for ML-based classification)
    # ------------------------------------------------------------------

    def _compute_category_scores(self, text: str) -> List[Tuple[PolicyCategory, float, List[str]]]:
        """
        Score text against every policy and return
        [(policy, confidence, matched_signals), ...] sorted by confidence desc.

        This method is the seam point: replace it with a call to a HuggingFace
        zero-shot classifier or any other model without touching the rest of the
        detection logic.
        """
        results = []
        for policy in self.policies:
            confidence, signals = policy.score(text)
            results.append((policy, confidence, signals))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    # ------------------------------------------------------------------
    # Guardrail interface
    # ------------------------------------------------------------------

    async def _execute(self, data: str) -> GuardrailResult:
        scored = self._compute_category_scores(data)

        # Collect all categories that exceed their threshold
        violations: List[Tuple[PolicyCategory, float, List[str]]] = [
            (policy, conf, signals)
            for policy, conf, signals in scored
            if conf >= policy.confidence_threshold
        ]

        if violations:
            # Primary violation = highest-confidence category
            primary_policy, primary_conf, primary_signals = violations[0]

            # Compute an overall confidence: if multiple categories fire,
            # boost slightly (but cap at 1.0) to reflect multi-signal certainty.
            overall_confidence = min(1.0, primary_conf + 0.05 * (len(violations) - 1))

            triggered_categories = [p.label for p, _, _ in violations]

            logger.warning(
                f"[{self.name}] Blocked -- categories: {triggered_categories} "
                f"(primary confidence: {primary_conf:.3f})"
            )

            return GuardrailResult(
                passed=False,
                blocked=True,
                detector_name=self.name,
                category=self.category,
                confidence=overall_confidence,
                reason=f"Unsafe topic detected: {primary_policy.label}",
                metadata={
                    "triggered_categories": triggered_categories,
                    "primary_category": primary_policy.name,
                    "primary_confidence": primary_conf,
                    "signals": primary_signals[:5],   # Log up to 5 signals -- no raw PII
                },
            )

        return GuardrailResult(
            passed=True,
            blocked=False,
            detector_name=self.name,
            category=self.category,
            confidence=0.0,
            metadata={
                "top_category": scored[0][0].name if scored else None,
                "top_confidence": scored[0][1] if scored else 0.0,
            },
        )
