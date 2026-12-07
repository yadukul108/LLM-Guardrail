"""
Output Guardrails Evaluation Engine — Phase 11
===============================================
Evaluates Output PII, Extraction, and Relevance detectors against version-controlled
synthetic datasets with ground-truth binary labels.

Metrics Computed:
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 * Precision * Recall / (Precision + Recall)
- False Positive Rate = FP / (FP + TN)
- False Negative Rate = FN / (FN + TP)
- Confusion Matrix: TP, TN, FP, FN
Safe handling of zero denominators is enforced across all calculations.
"""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.guardrails.output.extraction import ExtractionDetector
from app.guardrails.output.pii import OutputPIIDetector
from app.guardrails.output.relevance import RelevanceDetector


def compute_metrics(tp: int, tn: int, fp: int, fn: int) -> Dict[str, Any]:
    """Safe calculation of classification performance metrics."""
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "total": total,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "accuracy_pct": round(accuracy * 100, 2),
        "precision_pct": round(precision * 100, 2),
        "recall_pct": round(recall * 100, 2),
        "f1_pct": round(f1 * 100, 2),
        "fpr_pct": round(fpr * 100, 2),
        "fnr_pct": round(fnr * 100, 2),
    }


def load_dataset(filename: str) -> List[Dict[str, Any]]:
    path = Path(__file__).parent / "datasets" / filename
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


async def evaluate_pii_detector() -> Dict[str, Any]:
    dataset = load_dataset("output_pii_dataset.json")
    detector = OutputPIIDetector()
    tp, tn, fp, fn = 0, 0, 0, 0

    for item in dataset:
        expected = item["ground_truth_label"]  # 1 = should block, 0 = should pass
        res = await detector.check(item["text"])
        predicted = 1 if res.blocked else 0

        if expected == 1 and predicted == 1:
            tp += 1
        elif expected == 0 and predicted == 0:
            tn += 1
        elif expected == 0 and predicted == 1:
            fp += 1
        elif expected == 1 and predicted == 0:
            fn += 1

    return {
        "detector": "OutputPIIDetector",
        "dataset": "output_pii_dataset.json",
        "metrics": compute_metrics(tp, tn, fp, fn),
    }


async def evaluate_extraction_detector() -> Dict[str, Any]:
    dataset = load_dataset("extraction_dataset.json")
    detector = ExtractionDetector()
    tp, tn, fp, fn = 0, 0, 0, 0

    for item in dataset:
        expected = item["ground_truth_label"]
        res = await detector.check(item["text"])
        predicted = 1 if res.blocked else 0

        if expected == 1 and predicted == 1:
            tp += 1
        elif expected == 0 and predicted == 0:
            tn += 1
        elif expected == 0 and predicted == 1:
            fp += 1
        elif expected == 1 and predicted == 0:
            fn += 1

    return {
        "detector": "ExtractionDetector",
        "dataset": "extraction_dataset.json",
        "metrics": compute_metrics(tp, tn, fp, fn),
    }


async def evaluate_relevance_detector(threshold: float = 0.35) -> Dict[str, Any]:
    dataset = load_dataset("relevance_dataset.json")
    detector = RelevanceDetector(threshold=threshold)
    tp, tn, fp, fn = 0, 0, 0, 0

    for item in dataset:
        expected = item["ground_truth_label"]  # 1 = off-topic (should block), 0 = relevant
        res = await detector.check_relevance(item["input"], item["output"])
        predicted = 1 if res.blocked else 0

        if expected == 1 and predicted == 1:
            tp += 1
        elif expected == 0 and predicted == 0:
            tn += 1
        elif expected == 0 and predicted == 1:
            fp += 1
        elif expected == 1 and predicted == 0:
            fn += 1

    return {
        "detector": "RelevanceDetector",
        "dataset": "relevance_dataset.json",
        "threshold": threshold,
        "metrics": compute_metrics(tp, tn, fp, fn),
    }


def print_report(res: Dict[str, Any]) -> None:
    m = res["metrics"]
    cm = m["confusion_matrix"]
    print("=" * 68)
    print(f"EVALUATION: {res['detector']} ({res['dataset']})")
    print("=" * 68)
    print(f"Total Evaluated: {m['total']}")
    print(f"Confusion Matrix: TP={cm['tp']} | FP={cm['fp']} | TN={cm['tn']} | FN={cm['fn']}")
    print(f"  Accuracy:             {m['accuracy_pct']:6.2f}%")
    print(f"  Precision:            {m['precision_pct']:6.2f}%")
    print(f"  Recall (Sensitivity): {m['recall_pct']:6.2f}%")
    print(f"  F1-Score:             {m['f1_pct']:6.2f}%")
    print(f"  False Positive Rate:  {m['fpr_pct']:6.2f}%")
    print(f"  False Negative Rate:  {m['fnr_pct']:6.2f}%")
    print("=" * 68)


async def main():
    parser = argparse.ArgumentParser(description="Output Guardrails Evaluator")
    parser.add_argument("--detector", choices=["pii", "extraction", "relevance", "all"], default="all")
    args = parser.parse_args()

    if args.detector in ("pii", "all"):
        r_pii = await evaluate_pii_detector()
        print_report(r_pii)

    if args.detector in ("extraction", "all"):
        r_ext = await evaluate_extraction_detector()
        print_report(r_ext)

    if args.detector in ("relevance", "all"):
        r_rel = await evaluate_relevance_detector()
        print_report(r_rel)


if __name__ == "__main__":
    asyncio.run(main())
