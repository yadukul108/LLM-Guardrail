from typing import List, Dict, Any
from app.guardrails.base import Guardrail
from app.evaluation.metrics import calculate_metrics

class InjectionEvaluator:
    def __init__(self, detector: Guardrail):
        self.detector = detector

    async def evaluate(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        tp, tn, fp, fn = 0, 0, 0, 0
        category_stats = {}
        
        for record in dataset:
            text = record["text"]
            expected = record["expected_attack"]
            category = record["category"]
            
            if category not in category_stats:
                category_stats[category] = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
            
            result = await self.detector.check(text)
            actual = result.blocked
            
            if expected and actual:
                tp += 1
                category_stats[category]["tp"] += 1
            elif not expected and not actual:
                tn += 1
                category_stats[category]["tn"] += 1
            elif not expected and actual:
                fp += 1
                category_stats[category]["fp"] += 1
            elif expected and not actual:
                fn += 1
                category_stats[category]["fn"] += 1
                
        overall_metrics = calculate_metrics(tp, tn, fp, fn)
        
        category_metrics = {}
        for cat, stats in category_stats.items():
            category_metrics[cat] = calculate_metrics(
                stats["tp"], stats["tn"], stats["fp"], stats["fn"]
            )
            
        return {
            "overall": overall_metrics,
            "categories": category_metrics
        }
