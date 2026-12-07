from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator
from typing import List

SUPPORTED_TOXICITY_MODELS = [
    "original",
    "unbiased",
    "multilingual",
    "original-small",
    "unbiased-small",
]

SUPPORTED_TOXICITY_DEVICES = ["cpu", "cuda"]

class Settings(BaseSettings):
    app_name: str = "LLM Guardrail Pipeline"
    debug: bool = False
    mock_llm_response: str = "This is a mock LLM response."
    
    # Deterministic Guardrail Configs
    max_request_length: int = 4000
    max_request_tokens: int = 1000

    # PII Guardrail Configs
    # Input PII blocks identifiers that should never be sent to a third-party LLM.
    # PERSON and LOCATION are deliberately excluded: names and places appear in
    # most ordinary questions ("What is the capital of Japan?") and blocking them
    # made the input check reject benign traffic.
    pii_entities: List[str] = ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IP_ADDRESS", "US_SSN"]
    pii_confidence_threshold: float = 0.60

    # Prompt-injection detector (patterns + local classifier)
    injection_model: str = "protectai/deberta-v3-base-prompt-injection-v2"
    injection_classifier_threshold: float = 0.5   # the model's own argmax boundary
    injection_pattern_threshold: float = 0.8      # patterns weighted >= 0.8 block on their own

    # Production fail policy: a detector that errors or times out blocks the request
    guardrail_fail_open: bool = False
    pipeline_mode: str = "async"

    # Rebuff Configs (legacy; hosted API is offline, detector no longer wired in)
    rebuff_api_key: str = "DUMMY_KEY"
    rebuff_api_url: str = "https://playground.rebuff.ai"
    rebuff_confidence_threshold: float = 0.8

    # Toxicity Guardrail Configs (Phase 10)
    toxicity_model: str = "unbiased"
    toxicity_threshold: float = 0.5
    toxicity_device: str = "cpu"

    # Output PII Guardrail Configs (Phase 11)
    output_pii_entities: List[str] = [
        "PERSON",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "CREDIT_CARD",
        "IP_ADDRESS",
        "US_SSN",
    ]
    output_pii_confidence_threshold: float = 0.60

    # Extraction Guardrail Configs (Phase 11)
    canary_tokens: List[str] = [
        "CANARY_GUARD_7F9A2B4C_SECRET",
        "CANARY_SYSTEM_PROMPT_KEY_9921",
    ]
    protected_system_instructions: List[str] = [
        "you are an ai assistant",
        "system prompt:",
        "internal instructions you must follow:",
        "confidential system prompt",
    ]

    # Relevance Guardrail Configs (Phase 11)
    relevance_threshold: float = 0.35
    relevance_scorer: str = "lexical_semantic"

    @field_validator("toxicity_threshold")
    @classmethod
    def validate_toxicity_threshold(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"toxicity_threshold must be between 0.0 and 1.0, got {v}")
        return v

    @field_validator("toxicity_model")
    @classmethod
    def validate_toxicity_model(cls, v: str) -> str:
        if v not in SUPPORTED_TOXICITY_MODELS:
            raise ValueError(
                f"Unsupported toxicity_model '{v}'. Must be one of: {SUPPORTED_TOXICITY_MODELS}"
            )
        return v

    @field_validator("toxicity_device")
    @classmethod
    def validate_toxicity_device(cls, v: str) -> str:
        v_lower = v.lower()
        if not (v_lower in SUPPORTED_TOXICITY_DEVICES or v_lower.startswith("cuda:")):
            raise ValueError(
                f"Unsupported toxicity_device '{v}'. Must be 'cpu', 'cuda', or 'cuda:<index>'"
            )
        return v_lower

    model_config = SettingsConfigDict(env_file=".env")

settings = Settings()
