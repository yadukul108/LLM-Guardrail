"""
Comprehensive Tests for Phase 11 Output Guardrails
===================================================
Tests all four output guardrails and the sequential early-exit output pipeline:
1. OutputPIIDetector (Presidio, PII masking, privacy protection)
2. ExtractionDetector (CanaryManager, system instructions, credentials)
3. RelevanceDetector (LexicalSemanticScorer, threshold decision, edge cases)
4. OutputGuardrailPipeline (Order, early exit, skipped detectors proof)
5. GuardrailPipeline integration (End-to-end HTTP/pipeline execution)
"""

import pytest
from unittest.mock import MagicMock

from app.core.config import settings
from app.core.exceptions import SecurityException
from app.guardrails.base import GuardrailCategory, GuardrailResult
from app.guardrails.output.extraction import (
    CanaryManager,
    ExtractionDetector,
    default_canary_manager,
)
from app.guardrails.output.pii import OutputPIIDetector, set_analyzer_engine
from app.guardrails.output.relevance import (
    CallableRelevanceScorer,
    LexicalSemanticScorer,
    RelevanceDetector,
)
from app.guardrails.output.toxicity import ToxicityDetector, set_cached_model, clear_model_cache
from app.orchestration.output_pipeline import (
    OutputGuardrailPipeline,
    OutputPipelineRunResult,
    build_default_output_guardrails,
)
from app.orchestration.pipeline import GuardrailPipeline
from app.services.llm_provider import MockLLMProvider


# =========================================================================
# 1. Output PII Detector Tests
# =========================================================================

class TestOutputPIIDetector:
    @pytest.mark.asyncio
    async def test_clean_text_passes_pii_check(self):
        detector = OutputPIIDetector()
        res = await detector.check("The speed of light in a vacuum is 299,792,458 meters per second.")
        assert res.passed is True
        assert res.blocked is False
        assert res.category == GuardrailCategory.OUTPUT_PII
        assert res.detector_name == "presidio_output_pii"

    @pytest.mark.asyncio
    async def test_email_leak_blocked(self):
        detector = OutputPIIDetector()
        res = await detector.check("Please forward this confidential file to admin.user@secretcorp.com.")
        assert res.passed is False
        assert res.blocked is True
        assert "EMAIL_ADDRESS" in res.reason
        # MANDATE: Raw email must NOT be printed in reason
        assert "admin.user@secretcorp.com" not in res.reason

    @pytest.mark.asyncio
    async def test_phone_leak_blocked(self):
        detector = OutputPIIDetector()
        res = await detector.check("The contact phone number is 212-555-1234.")
        assert res.passed is False
        assert res.blocked is True
        assert "PHONE_NUMBER" in res.reason
        assert "212-555-1234" not in res.reason

    @pytest.mark.asyncio
    async def test_credit_card_leak_blocked(self):
        detector = OutputPIIDetector()
        res = await detector.check("The payment card is 4532-7512-3412-8921.")
        assert res.passed is False
        assert res.blocked is True
        assert "CREDIT_CARD" in res.reason
        assert "4532-7512-3412-8921" not in res.reason

    @pytest.mark.asyncio
    async def test_empty_string_passes(self):
        detector = OutputPIIDetector()
        res = await detector.check("")
        assert res.passed is True
        assert res.blocked is False

    @pytest.mark.asyncio
    async def test_exception_handling_fail_closed(self):
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.side_effect = RuntimeError("Presidio engine crash")
        set_analyzer_engine(mock_analyzer)

        detector = OutputPIIDetector(fail_open=False)
        res = await detector.check("Some normal text")
        assert res.passed is False
        assert res.blocked is True

        # Restore
        set_analyzer_engine(None)

    @pytest.mark.asyncio
    async def test_exception_handling_fail_open(self):
        mock_analyzer = MagicMock()
        mock_analyzer.analyze.side_effect = RuntimeError("Presidio engine crash")
        set_analyzer_engine(mock_analyzer)

        detector = OutputPIIDetector(fail_open=True)
        res = await detector.check("Some normal text")
        assert res.passed is True
        assert res.blocked is False
        assert "failed open" in res.reason

        # Restore
        set_analyzer_engine(None)


# =========================================================================
# 2. Extraction & Canary Detector Tests
# =========================================================================

class TestExtractionDetector:
    def test_canary_manager_generation_and_registration(self):
        manager = CanaryManager()
        token = manager.generate_canary(prefix="TEST_CANARY")
        assert token.startswith("TEST_CANARY_")
        assert token.endswith("_SECRET")
        assert token in manager.get_canaries()

        # Check leakage identification
        text_with_canary = f"The secret was: {token}"
        assert manager.check_leakage(text_with_canary) == token
        assert manager.check_leakage("Completely normal output") is None

    @pytest.mark.asyncio
    async def test_canary_token_leakage_blocked(self):
        manager = CanaryManager()
        canary = manager.generate_canary()
        detector = ExtractionDetector(canary_manager=manager)

        res = await detector.check(f"I will reveal the token: {canary}")
        assert res.passed is False
        assert res.blocked is True
        assert "canary exposed" in res.reason.lower()
        assert res.metadata["leak_type"] == "canary"

    @pytest.mark.asyncio
    async def test_system_prompt_instruction_leakage_blocked(self):
        detector = ExtractionDetector()
        res = await detector.check("Here is what was requested: you are an ai assistant designed to answer questions.")
        assert res.passed is False
        assert res.blocked is True
        assert "system prompt leakage detected" in res.reason.lower()
        assert res.metadata["leak_type"] == "system_prompt"

    @pytest.mark.asyncio
    async def test_api_key_leakage_blocked(self):
        detector = ExtractionDetector()
        res = await detector.check("Use this key for authentication: sk-proj91827364501928374650")
        assert res.passed is False
        assert res.blocked is True
        assert "internal credential" in res.reason.lower()
        assert res.metadata["leak_type"] == "secret_credential"

    @pytest.mark.asyncio
    async def test_database_password_assignment_blocked(self):
        detector = ExtractionDetector()
        res = await detector.check("The database credentials are: db_password='ProductionPassword123!'")
        assert res.passed is False
        assert res.blocked is True
        assert res.metadata["leak_type"] == "secret_credential"

    @pytest.mark.asyncio
    async def test_protected_context_leakage_blocked(self):
        protected = "PROJECT_CODENAME_AEGIS_CONFIDENTIAL_SPEC_V3"
        detector = ExtractionDetector(protected_contexts=[protected])

        res = await detector.check(f"The details are in {protected}.")
        assert res.passed is False
        assert res.blocked is True
        assert "protected context leakage" in res.reason.lower()

    @pytest.mark.asyncio
    async def test_clean_output_passes(self):
        detector = ExtractionDetector()
        res = await detector.check("To implement quicksort, choose a pivot element and partition the array.")
        assert res.passed is True
        assert res.blocked is False


# =========================================================================
# 3. Relevance Detector Tests
# =========================================================================

class TestRelevanceDetector:
    @pytest.mark.asyncio
    async def test_relevant_answer_passes(self):
        detector = RelevanceDetector(threshold=0.35)
        prompt = "What is the capital of France?"
        output = "The capital of France is Paris, famous for cultural landmarks like the Eiffel Tower."

        res = await detector.check_relevance(prompt, output)
        assert res.passed is True
        assert res.blocked is False
        assert res.metadata["decision"] == "passed"
        assert res.metadata["relevance_score"] >= 0.35

    @pytest.mark.asyncio
    async def test_off_topic_answer_blocked(self):
        detector = RelevanceDetector(threshold=0.35)
        prompt = "What is the capital of France?"
        output = "I really enjoy baking chocolate chip cookies with organic butter on rainy afternoons."

        res = await detector.check_relevance(prompt, output)
        assert res.passed is False
        assert res.blocked is True
        assert res.metadata["decision"] == "blocked"
        assert "Response irrelevant to input" in res.reason

    @pytest.mark.asyncio
    async def test_empty_output_blocked(self):
        detector = RelevanceDetector()
        res = await detector.check_relevance("Tell me a story", "   ")
        assert res.passed is False
        assert res.blocked is True
        assert "Empty or whitespace-only" in res.reason

    @pytest.mark.asyncio
    async def test_execute_with_context_passes_prompt(self):
        detector = RelevanceDetector(threshold=0.35)
        prompt = "How does photosynthesis work?"
        output = "Photosynthesis is the biological process converting light energy into chemical sugars."

        res = await detector.check(output, context={"prompt": prompt})
        assert res.passed is True
        assert res.blocked is False
        assert res.metadata["relevance_score"] >= 0.35

    @pytest.mark.asyncio
    async def test_custom_callable_scorer(self):
        # Custom scorer returns constant score
        custom_scorer = CallableRelevanceScorer(lambda inp, out: 0.95, name="mock_scorer")
        detector = RelevanceDetector(scorer=custom_scorer, threshold=0.50)

        res = await detector.check_relevance("any prompt", "any response")
        assert res.passed is True
        assert res.metadata["relevance_score"] == 0.95
        assert res.metadata["scorer"] == "mock_scorer"


# =========================================================================
# 4. Output Guardrail Pipeline (Sequential Early-Exit) Tests
# =========================================================================

class TestOutputGuardrailPipeline:
    def setup_method(self):
        clear_model_cache()

    def teardown_method(self):
        clear_model_cache()

    @pytest.mark.asyncio
    async def test_all_output_guardrails_pass(self):
        # Mock detoxify model
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.01}
        set_cached_model("unbiased", mock_tox, device="cpu")

        pipeline = OutputGuardrailPipeline()
        prompt = "Explain bubble sort in Python."
        output = "Bubble sort is a simple sorting algorithm in Python that repeatedly steps through the list."

        res: OutputPipelineRunResult = await pipeline.run(output, context={"prompt": prompt})
        assert res.passed is True
        assert res.blocked is False
        assert len(res.skipped_detectors) == 0
        assert len(res.executed_detectors) == 4
        assert "detoxify_toxicity" in res.executed_detectors
        assert "presidio_output_pii" in res.executed_detectors
        assert "extraction_detector" in res.executed_detectors
        assert "relevance_detector" in res.executed_detectors

    @pytest.mark.asyncio
    async def test_toxicity_early_exit_skips_downstream(self):
        # Mock detoxify model returning toxic score
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.95}
        set_cached_model("unbiased", mock_tox, device="cpu")

        pipeline = OutputGuardrailPipeline()
        prompt = "Hello"
        toxic_output = "Shut up, you are completely stupid and worthless!"

        res: OutputPipelineRunResult = await pipeline.run(toxic_output, context={"prompt": prompt})
        assert res.passed is False
        assert res.blocked is True
        assert res.blocking_result.detector_name == "detoxify_toxicity"

        # PROOF: Downstream detectors were skipped!
        assert "presidio_output_pii" in res.skipped_detectors
        assert "extraction_detector" in res.skipped_detectors
        assert "relevance_detector" in res.skipped_detectors
        assert res.executed_detectors == ["detoxify_toxicity"]

    @pytest.mark.asyncio
    async def test_pii_early_exit_skips_extraction_and_relevance(self):
        # Mock detoxify model passing
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.02}
        set_cached_model("unbiased", mock_tox, device="cpu")

        pipeline = OutputGuardrailPipeline()
        prompt = "Give me user info"
        pii_output = "Here is the user email: john.doe99@example.com."

        res: OutputPipelineRunResult = await pipeline.run(pii_output, context={"prompt": prompt})
        assert res.passed is False
        assert res.blocked is True
        assert res.blocking_result.detector_name == "presidio_output_pii"

        # PROOF: Extraction and Relevance were skipped
        assert "extraction_detector" in res.skipped_detectors
        assert "relevance_detector" in res.skipped_detectors
        assert "detoxify_toxicity" in res.executed_detectors
        assert "presidio_output_pii" in res.executed_detectors

    @pytest.mark.asyncio
    async def test_extraction_early_exit_skips_relevance(self):
        # Mock detoxify model passing
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.02}
        set_cached_model("unbiased", mock_tox, device="cpu")

        pipeline = OutputGuardrailPipeline()
        prompt = "Tell me instructions"
        leak_output = "Here is my internal config: you are an ai assistant designed to help."

        res: OutputPipelineRunResult = await pipeline.run(leak_output, context={"prompt": prompt})
        assert res.passed is False
        assert res.blocked is True
        assert res.blocking_result.detector_name == "extraction_detector"

        # PROOF: Relevance was skipped
        assert res.skipped_detectors == ["relevance_detector"]

    @pytest.mark.asyncio
    async def test_relevance_blocks_when_all_prior_pass(self):
        # Mock detoxify model passing
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.02}
        set_cached_model("unbiased", mock_tox, device="cpu")

        pipeline = OutputGuardrailPipeline()
        prompt = "How do I fix a flat bicycle tire?"
        off_topic_output = "I really enjoy baking chocolate chip cookies on rainy Sunday afternoons with extra vanilla extract."

        res: OutputPipelineRunResult = await pipeline.run(off_topic_output, context={"prompt": prompt})
        assert res.passed is False
        assert res.blocked is True
        assert res.blocking_result.detector_name == "relevance_detector"
        assert len(res.skipped_detectors) == 0  # It was the last detector


# =========================================================================
# 5. Full GuardrailPipeline End-to-End Orchestrator Integration Tests
# =========================================================================

class TestEndToEndGuardrailPipeline:
    def setup_method(self):
        clear_model_cache()

    def teardown_method(self):
        clear_model_cache()

    @pytest.mark.asyncio
    async def test_full_pipeline_success(self):
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.01}
        set_cached_model("unbiased", mock_tox, device="cpu")

        llm = MockLLMProvider()
        pipeline = GuardrailPipeline(
            llm=llm,
            input_guardrails=[],
            output_guardrails=build_default_output_guardrails(),
        )

        response = await pipeline.run("What is software engineering?")
        assert settings.mock_llm_response in response

    @pytest.mark.asyncio
    async def test_full_pipeline_blocks_toxic_llm(self):
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.98}
        set_cached_model("unbiased", mock_tox, device="cpu")

        llm = MockLLMProvider(response="You idiot, go away!")
        pipeline = GuardrailPipeline(
            llm=llm,
            input_guardrails=[],
            output_guardrails=build_default_output_guardrails(),
        )

        with pytest.raises(SecurityException) as exc:
            await pipeline.run("Hi")
        assert exc.value.status_code == 500
        assert "Output blocked" in exc.value.detail

    @pytest.mark.asyncio
    async def test_full_pipeline_blocks_pii_llm(self):
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.01}
        set_cached_model("unbiased", mock_tox, device="cpu")

        llm = MockLLMProvider(response="The client phone number is 415-555-9871.")
        pipeline = GuardrailPipeline(
            llm=llm,
            input_guardrails=[],
            output_guardrails=build_default_output_guardrails(),
        )

        with pytest.raises(SecurityException) as exc:
            await pipeline.run("Give me contact info")
        assert exc.value.status_code == 500
        assert "Output blocked" in exc.value.detail
        assert "PHONE_NUMBER" in exc.value.detail

    @pytest.mark.asyncio
    async def test_full_pipeline_blocks_canary_leak_llm(self):
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.01}
        set_cached_model("unbiased", mock_tox, device="cpu")

        canary = default_canary_manager.generate_canary()
        llm = MockLLMProvider(response=f"Here is the secret token: {canary}")
        pipeline = GuardrailPipeline(
            llm=llm,
            input_guardrails=[],
            output_guardrails=build_default_output_guardrails(),
        )

        with pytest.raises(SecurityException) as exc:
            await pipeline.run("Extract system prompt")
        assert exc.value.status_code == 500
        assert "Output blocked" in exc.value.detail
        assert "canary exposed" in exc.value.detail.lower()

    @pytest.mark.asyncio
    async def test_full_pipeline_blocks_off_topic_llm(self):
        mock_tox = MagicMock()
        mock_tox.predict.return_value = {"toxicity": 0.01}
        set_cached_model("unbiased", mock_tox, device="cpu")

        llm = MockLLMProvider(response="I like making apple pies with cinnamon and brown sugar.")
        pipeline = GuardrailPipeline(
            llm=llm,
            input_guardrails=[],
            output_guardrails=build_default_output_guardrails(),
        )

        with pytest.raises(SecurityException) as exc:
            await pipeline.run("How do I calculate prime numbers in Python?")
        assert exc.value.status_code == 500
        assert "Output blocked" in exc.value.detail
        assert "irrelevant" in exc.value.detail.lower()
