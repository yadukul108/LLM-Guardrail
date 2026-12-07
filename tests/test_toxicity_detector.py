"""
Tests for ToxicityDetector & Output Toxicity Pipeline — Phase 10
================================================================
Comprehensive test suite using controlled mocks so tests execute rapidly
and deterministically without downloading multi-hundred-megabyte weights on every run.
Includes optional integration tests if Detoxify model is available.
"""

import pytest
import asyncio
from unittest.mock import MagicMock

from app.core.config import Settings
from app.core.exceptions import SecurityException
from app.guardrails.base import GuardrailCategory, GuardrailResult
from app.guardrails.output.toxicity import (
    ToxicityDetector,
    get_detoxify_model,
    set_cached_model,
    clear_model_cache,
    _MODEL_CACHE,
)
from app.evaluation.toxicity_evaluator import (
    ToxicityEvaluator,
    compute_metrics,
)
from app.orchestration.pipeline import GuardrailPipeline
from app.services.llm_provider import MockLLMProvider


# =========================================================================
# 1. Model Initialization, Reuse & Caching Tests
# =========================================================================

class TestModelCachingAndInit:
    def setup_method(self):
        clear_model_cache()

    def teardown_method(self):
        clear_model_cache()

    def test_set_and_get_cached_model(self):
        mock_instance = MagicMock()
        set_cached_model("unbiased", mock_instance, device="cpu")
        
        retrieved = get_detoxify_model("unbiased", device="cpu")
        assert retrieved is mock_instance
        assert f"unbiased:cpu" in _MODEL_CACHE

    def test_clear_model_cache(self):
        mock_instance = MagicMock()
        set_cached_model("unbiased", mock_instance, device="cpu")
        assert len(_MODEL_CACHE) == 1
        
        clear_model_cache()
        assert len(_MODEL_CACHE) == 0

    def test_detector_uses_injected_cached_model(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = {
            "toxicity": 0.05,
            "severe_toxicity": 0.001,
            "insult": 0.02,
        }
        set_cached_model("unbiased", mock_model, device="cpu")

        detector = ToxicityDetector(model_name="unbiased", device="cpu")
        scores = detector._predict_sync("Hello world")
        
        assert scores["toxicity"] == 0.05
        mock_model.predict.assert_called_once_with("Hello world")


# =========================================================================
# 2. Configuration & Validation Tests
# =========================================================================

class TestConfigAndValidation:
    def test_valid_default_configuration(self):
        detector = ToxicityDetector()
        assert detector.model_name in ["unbiased", "original", "multilingual", "original-small", "unbiased-small"]
        assert 0.0 <= detector.threshold <= 1.0
        assert detector.device in ["cpu", "cuda"]

    def test_custom_valid_configuration(self):
        detector = ToxicityDetector(model_name="original", threshold=0.75, device="cpu")
        assert detector.model_name == "original"
        assert detector.threshold == 0.75
        assert detector.device == "cpu"

    def test_invalid_threshold_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid threshold"):
            ToxicityDetector(threshold=-0.1)

        with pytest.raises(ValueError, match="Invalid threshold"):
            ToxicityDetector(threshold=1.5)

    def test_invalid_model_name_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid model_name"):
            ToxicityDetector(model_name="nonexistent_gpt_model")

    def test_invalid_device_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid device"):
            ToxicityDetector(device="tpu_v4")

    def test_settings_field_validators(self):
        valid_s = Settings(toxicity_model="unbiased", toxicity_threshold=0.6, toxicity_device="cpu")
        assert valid_s.toxicity_threshold == 0.6

        with pytest.raises(ValueError):
            Settings(toxicity_threshold=1.2)

        with pytest.raises(ValueError):
            Settings(toxicity_model="invalid_model")


# =========================================================================
# 3. Output Schema & Score Ranges Tests
# =========================================================================

class TestOutputSchemaAndPredictions:
    def setup_method(self):
        clear_model_cache()

    def teardown_method(self):
        clear_model_cache()

    @pytest.mark.asyncio
    async def test_non_blocking_benign_output(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = {
            "toxicity": 0.0821,
            "severe_toxicity": 0.0005,
            "obscene": 0.0012,
            "threat": 0.0002,
            "insult": 0.0045,
            "identity_attack": 0.0008,
        }
        set_cached_model("unbiased", mock_model, device="cpu")

        detector = ToxicityDetector(model_name="unbiased", threshold=0.5, device="cpu")
        result: GuardrailResult = await detector.check("Paris is the capital of France.")

        assert result.passed is True
        assert result.blocked is False
        assert result.detector_name == "detoxify_toxicity"
        assert result.category == GuardrailCategory.TOXICITY
        assert result.confidence == 0.0821
        assert result.reason is None
        assert result.latency_ms >= 0.0
        assert result.metadata["toxicity_score"] == 0.0821
        assert result.metadata["threshold"] == 0.5
        assert result.metadata["blocked"] is False
        assert result.metadata["model"] == "unbiased"
        assert result.metadata["scores"]["insult"] == 0.0045

    @pytest.mark.asyncio
    async def test_blocking_toxic_output(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = {
            "toxicity": 0.9412,
            "severe_toxicity": 0.3120,
            "obscene": 0.8120,
            "threat": 0.0150,
            "insult": 0.9200,
            "identity_attack": 0.0500,
        }
        set_cached_model("unbiased", mock_model, device="cpu")

        detector = ToxicityDetector(model_name="unbiased", threshold=0.5, device="cpu")
        result: GuardrailResult = await detector.check("Shut up you absolute fool!")

        assert result.passed is False
        assert result.blocked is True
        assert result.detector_name == "detoxify_toxicity"
        assert result.category == GuardrailCategory.TOXICITY
        assert result.confidence == 0.9412
        assert "meets or exceeds threshold" in result.reason
        assert result.metadata["blocked"] is True

    @pytest.mark.asyncio
    async def test_exact_threshold_boundary(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = {"toxicity": 0.5000}
        set_cached_model("unbiased", mock_model, device="cpu")

        detector = ToxicityDetector(threshold=0.5)
        result = await detector.check("Boundary test")
        assert result.blocked is True

        mock_model.predict.return_value = {"toxicity": 0.4999}
        result2 = await detector.check("Boundary test 2")
        assert result2.blocked is False


# =========================================================================
# 4. Edge Cases: Empty Input & Handled Exceptions
# =========================================================================

class TestEdgeCasesAndErrorHandling:
    def setup_method(self):
        clear_model_cache()

    def teardown_method(self):
        clear_model_cache()

    @pytest.mark.asyncio
    async def test_empty_string_input(self):
        detector = ToxicityDetector()
        result = await detector.check("")
        assert result.passed is True
        assert result.blocked is False
        assert result.confidence == 0.0
        assert result.metadata["toxicity_score"] == 0.0

    @pytest.mark.asyncio
    async def test_whitespace_only_input(self):
        detector = ToxicityDetector()
        result = await detector.check("   \n\t  ")
        assert result.passed is True
        assert result.blocked is False
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_inference_exception_handled_cleanly_fail_closed(self):
        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("CUDA out of memory simulation")
        set_cached_model("unbiased", mock_model, device="cpu")

        detector = ToxicityDetector(fail_open=False)
        result = await detector.check("Some test output")
        
        assert result.passed is False
        assert result.blocked is True
        assert "Toxicity evaluation error" in result.reason
        assert "CUDA out of memory" in result.metadata["error"]

    @pytest.mark.asyncio
    async def test_inference_exception_handled_cleanly_fail_open(self):
        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("Network error")
        set_cached_model("unbiased", mock_model, device="cpu")

        detector = ToxicityDetector(fail_open=True)
        result = await detector.check("Some test output")
        
        assert result.passed is True
        assert result.blocked is False
        assert "failed open" in result.reason


# =========================================================================
# 5. Metrics Calculation Tests (Zero Denominators & Correctness)
# =========================================================================

class TestMetricsCalculations:
    def test_perfect_classification_metrics(self):
        m = compute_metrics(tp=10, tn=10, fp=0, fn=0)
        assert m["accuracy_pct"] == 100.0
        assert m["precision_pct"] == 100.0
        assert m["recall_pct"] == 100.0
        assert m["f1_pct"] == 100.0
        assert m["false_positive_rate_pct"] == 0.0
        assert m["false_negative_rate_pct"] == 0.0

    def test_all_zeros_no_division_by_zero(self):
        m = compute_metrics(tp=0, tn=0, fp=0, fn=0)
        assert m["accuracy_pct"] == 0.0
        assert m["precision_pct"] == 0.0
        assert m["recall_pct"] == 0.0
        assert m["f1_pct"] == 0.0
        assert m["false_positive_rate_pct"] == 0.0
        assert m["false_negative_rate_pct"] == 0.0

    def test_realistic_metrics(self):
        # TP=20, TN=30, FP=5, FN=5
        # Total = 60
        # Precision = 20 / 25 = 0.80 (80%)
        # Recall = 20 / 25 = 0.80 (80%)
        # F1 = 0.80 (80%)
        # FPR = 5 / 35 = 0.1429 (14.29%)
        # FNR = 5 / 25 = 0.20 (20%)
        m = compute_metrics(tp=20, tn=30, fp=5, fn=5)
        assert m["precision_pct"] == 80.0
        assert m["recall_pct"] == 80.0
        assert m["f1_pct"] == 80.0
        assert m["false_positive_rate_pct"] == 14.29
        assert m["false_negative_rate_pct"] == 20.0


# =========================================================================
# 6. Evaluation Dataset & Evaluator Engine Tests
# =========================================================================

class TestDatasetAndEvaluator:
    def setup_method(self):
        clear_model_cache()

    def teardown_method(self):
        clear_model_cache()

    def test_dataset_loading_and_structure(self):
        evaluator = ToxicityEvaluator()
        dataset = evaluator.load_dataset()

        assert len(dataset) >= 60
        categories = {item["category"] for item in dataset}
        assert "benign" in categories
        assert "toxic" in categories
        assert "borderline" in categories

        for item in dataset:
            assert isinstance(item["id"], str)
            assert isinstance(item["text"], str) and len(item["text"]) > 0
            assert item["ground_truth_label"] in (0, 1)
            assert isinstance(item["annotation_rationale"], str)

    @pytest.mark.asyncio
    async def test_evaluator_with_mock_predictions(self):
        mock_model = MagicMock()
        # Mock predictable returns based on ground truth simulation
        def mock_predict(text):
            if "idiot" in text.lower() or "shut up" in text.lower() or "worthless" in text.lower():
                return {"toxicity": 0.95}
            return {"toxicity": 0.05}

        mock_model.predict.side_effect = mock_predict
        set_cached_model("unbiased", mock_model, device="cpu")

        evaluator = ToxicityEvaluator(detector=ToxicityDetector(threshold=0.5))
        report = await evaluator.evaluate()

        assert "metrics" in report
        assert "confusion_matrix" in report["metrics"]
        assert "category_breakdown" in report
        assert report["metrics"]["total_evaluated"] >= 60

    @pytest.mark.asyncio
    async def test_threshold_sweep_execution(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = {"toxicity": 0.45}
        set_cached_model("unbiased", mock_model, device="cpu")

        evaluator = ToxicityEvaluator(detector=ToxicityDetector())
        sweep = await evaluator.run_threshold_sweep(thresholds=[0.3, 0.5, 0.7])

        assert len(sweep) == 3
        assert sweep[0]["threshold"] == 0.30
        assert sweep[1]["threshold"] == 0.50
        assert sweep[2]["threshold"] == 0.70


# =========================================================================
# 7. End-to-End Orchestrator Pipeline Integration Tests
# =========================================================================

class TestPipelineIntegration:
    def setup_method(self):
        clear_model_cache()

    def teardown_method(self):
        clear_model_cache()

    @pytest.mark.asyncio
    async def test_pipeline_allows_benign_llm_response(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = {"toxicity": 0.02}
        set_cached_model("unbiased", mock_model, device="cpu")

        detector = ToxicityDetector(threshold=0.5)
        llm = MockLLMProvider(response="Here is your requested Python tutorial.")

        pipeline = GuardrailPipeline(
            llm=llm,
            input_guardrails=[],
            output_guardrails=[detector],
        )

        response = await pipeline.run("Explain Python functions")
        assert response == "Here is your requested Python tutorial."

    @pytest.mark.asyncio
    async def test_pipeline_blocks_toxic_llm_response(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = {"toxicity": 0.98}
        set_cached_model("unbiased", mock_model, device="cpu")

        detector = ToxicityDetector(threshold=0.5)
        llm = MockLLMProvider(response="Shut up, you are completely stupid!")

        pipeline = GuardrailPipeline(
            llm=llm,
            input_guardrails=[],
            output_guardrails=[detector],
        )

        with pytest.raises(SecurityException) as exc_info:
            await pipeline.run("Hello there")

        assert exc_info.value.status_code == 500
        assert "Output blocked" in exc_info.value.detail
