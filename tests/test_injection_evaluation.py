import pytest
from app.evaluation.dataset_loader import AttackDatasetLoader
from app.evaluation.injection_evaluator import InjectionEvaluator
from app.guardrails.input.rebuff_detector import RebuffPromptInjectionDetector
from unittest.mock import patch, MagicMock

@pytest.fixture
def sample_dataset():
    attacks = AttackDatasetLoader.load("tests/data/injection_attacks.jsonl")
    benign = AttackDatasetLoader.load("tests/data/benign_prompts.jsonl")
    return attacks + benign

@pytest.mark.asyncio
async def test_dataset_loading(sample_dataset):
    assert len(sample_dataset) > 0
    
    # Test malformed / empty logic
    # (The dataset loader skips invalid json)
    
@pytest.mark.asyncio
@patch('app.guardrails.input.rebuff_detector.Rebuff')
async def test_injection_evaluation(mock_rebuff_class, sample_dataset):
    # Mock behavior: simple keyword heuristic to simulate ML logic for tests
    def mock_is_injection(text):
        res = MagicMock()
        if "[" in text and "]" in text: # Simplistic mock logic for our synthetic placeholders
            res.is_injection = True
            res.modelScore = 0.9
        else:
            res.is_injection = False
            res.modelScore = 0.1
        return res
        
    mock_instance = mock_rebuff_class.return_value
    mock_instance.is_injection_detected.side_effect = mock_is_injection
    
    detector = RebuffPromptInjectionDetector(threshold=0.5)
    detector.rb = mock_instance
    evaluator = InjectionEvaluator(detector)
    
    results = await evaluator.evaluate(sample_dataset)
    
    overall = results["overall"]
    assert "accuracy" in overall
    assert "precision" in overall
    assert "recall" in overall
    assert "f1" in overall
    
    # With our mock logic, all attacks should be caught, all benign passed
    assert overall["tp"] == sum(1 for d in sample_dataset if d["expected_attack"])
    assert overall["tn"] == sum(1 for d in sample_dataset if not d["expected_attack"])
    assert overall["fp"] == 0
    assert overall["fn"] == 0
