from typing import List, Dict, Any
from app.guardrails.base import Guardrail
from app.evaluation.injection_evaluator import InjectionEvaluator

class ThresholdAnalyzer:
    def __init__(self, detector_class: type, thresholds: List[float]):
        self.detector_class = detector_class
        self.thresholds = thresholds

    async def run_analysis(self, dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results = []
        for threshold in self.thresholds:
            # Instantiate detector with specific threshold
            detector = self.detector_class(threshold=threshold)
            evaluator = InjectionEvaluator(detector)
            
            metrics = await evaluator.evaluate(dataset)
            overall = metrics["overall"]
            
            results.append({
                "threshold": threshold,
                "precision": overall["precision"],
                "recall": overall["recall"],
                "f1": overall["f1"],
                "false_positive_rate": overall["false_positive_rate"],
                "false_negative_rate": overall["false_negative_rate"]
            })
            
        return results
