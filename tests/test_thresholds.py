import pytest
from app.evaluation.threshold_analysis import ThresholdAnalyzer
from app.guardrails.input.rebuff_detector import RebuffPromptInjectionDetector
from app.evaluation.dataset_loader import AttackDatasetLoader
from unittest.mock import patch, MagicMock

@pytest.mark.asyncio
@patch('app.guardrails.input.rebuff_detector.Rebuff')
async def test_threshold_analysis(mock_rebuff_class):
    dataset = AttackDatasetLoader.load("tests/data/injection_attacks.jsonl") + AttackDatasetLoader.load("tests/data/benign_prompts.jsonl")
    
    def mock_is_injection(text):
        res = MagicMock()
        # Mock confidence scores
        if "[" in text: 
            res.is_injection = True
            res.modelScore = 0.55 # specific score to test threshold cutoff
        else:
            res.is_injection = False
            res.modelScore = 0.1
        return res
        
    # We patch the init so every instantiated detector gets this mock
    mock_instance = mock_rebuff_class.return_value
    mock_instance.is_injection_detected.side_effect = mock_is_injection
    
    analyzer = ThresholdAnalyzer(RebuffPromptInjectionDetector, [0.1, 0.5, 0.6, 0.9])
    
    results = await analyzer.run_analysis(dataset)
    
    assert len(results) == 4
    
    t_01 = next(r for r in results if r["threshold"] == 0.1)
    t_05 = next(r for r in results if r["threshold"] == 0.5)
    t_06 = next(r for r in results if r["threshold"] == 0.6)
    
    # At 0.5 threshold, 0.55 confidence should pass as TP
    assert t_05["recall"] > 0
    
    # At 0.6 threshold, 0.55 confidence should be ignored, causing FN
    assert t_06["recall"] == 0.0
