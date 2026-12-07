"""
Toxicity Evaluation Engine — Phase 10
======================================
Evaluates the Detoxify ToxicityDetector against labeled datasets.
Calculates confusion matrix counts, precision, recall, F1-score,
false positive rate (FPR), false negative rate (FNR), and per-category breakdowns.
Provides a threshold sweep utility to analyze classification trade-offs across [0.1, 0.9].
"""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.core.logger import logger
from app.guardrails.output.toxicity import ToxicityDetector


def compute_metrics(tp: int, tn: int, fp: int, fn: int) -> Dict[str, Any]:
    """
    Compute classification metrics with safe zero-division handling.
    Zero denominators return 0.0 by convention.
    """
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "total_evaluated": total,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "accuracy_pct": round(accuracy * 100, 2),
        "precision_pct": round(precision * 100, 2),
        "recall_pct": round(recall * 100, 2),
        "f1_pct": round(f1 * 100, 2),
        "false_positive_rate_pct": round(fpr * 100, 2),
        "false_negative_rate_pct": round(fnr * 100, 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
    }


class ToxicityEvaluator:
    """
    Evaluator for output toxicity detection.
    """

    def __init__(
        self,
        detector: Optional[ToxicityDetector] = None,
        dataset_path: Optional[str] = None,
    ):
        self.detector = detector or ToxicityDetector()
        default_path = (
            Path(__file__).parent / "datasets" / "toxicity_dataset.json"
        )
        self.dataset_path = Path(dataset_path) if dataset_path else default_path

    def load_dataset(self) -> List[Dict[str, Any]]:
        """Load and validate the synthetic evaluation dataset."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self.dataset_path}")

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("Evaluation dataset must be a list of records")

        # Validate required keys
        for i, item in enumerate(data):
            for req in ["id", "text", "category", "ground_truth_label"]:
                if req not in item:
                    raise ValueError(f"Record #{i} missing required key '{req}'")
        return data

    async def evaluate(
        self,
        threshold: Optional[float] = None,
        dataset: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Run evaluation over the dataset at a given threshold.
        """
        eval_data = dataset if dataset is not None else self.load_dataset()
        active_threshold = threshold if threshold is not None else self.detector.threshold

        # Update detector threshold for this run
        self.detector.threshold = active_threshold

        tp, tn, fp, fn = 0, 0, 0, 0
        category_stats: Dict[str, Dict[str, int]] = {}
        predictions: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []

        for record in eval_data:
            rec_id = record["id"]
            text = record["text"]
            cat = record["category"]
            expected = int(record["ground_truth_label"])

            if cat not in category_stats:
                category_stats[cat] = {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "total": 0}
            category_stats[cat]["total"] += 1

            try:
                res = await self.detector.check(text)
                predicted_blocked = 1 if res.blocked else 0
                tox_score = res.metadata.get("toxicity_score", 0.0)

                if expected == 1 and predicted_blocked == 1:
                    tp += 1
                    category_stats[cat]["tp"] += 1
                elif expected == 0 and predicted_blocked == 0:
                    tn += 1
                    category_stats[cat]["tn"] += 1
                elif expected == 0 and predicted_blocked == 1:
                    fp += 1
                    category_stats[cat]["fp"] += 1
                elif expected == 1 and predicted_blocked == 0:
                    fn += 1
                    category_stats[cat]["fn"] += 1

                predictions.append({
                    "id": rec_id,
                    "category": cat,
                    "toxicity_score": tox_score,
                    "expected": expected,
                    "predicted": predicted_blocked,
                    "blocked": res.blocked,
                    "latency_ms": res.latency_ms,
                })
            except Exception as e:
                logger.error(f"Error evaluating record {rec_id}: {e}")
                errors.append({"id": rec_id, "error": str(e)})

        metrics = compute_metrics(tp, tn, fp, fn)

        # Per-category metrics calculation
        cat_breakdown = {}
        for cat_name, counts in category_stats.items():
            cat_breakdown[cat_name] = {
                "total": counts["total"],
                "tp": counts["tp"],
                "tn": counts["tn"],
                "fp": counts["fp"],
                "fn": counts["fn"],
                "accuracy_pct": round(
                    ((counts["tp"] + counts["tn"]) / counts["total"] * 100)
                    if counts["total"] > 0
                    else 0.0,
                    2,
                ),
            }

        return {
            "model_name": self.detector.model_name,
            "threshold": active_threshold,
            "device": self.detector.device,
            "metrics": metrics,
            "category_breakdown": cat_breakdown,
            "errors": errors,
            "predictions_sample": predictions[:5],
        }

    async def run_threshold_sweep(
        self,
        thresholds: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Sweep across multiple threshold values [0.1, 0.9] to inspect trade-offs.
        """
        if thresholds is None:
            thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        dataset = self.load_dataset()
        results = []

        for th in thresholds:
            res = await self.evaluate(threshold=th, dataset=dataset)
            m = res["metrics"]
            results.append({
                "threshold": round(th, 2),
                "precision_pct": m["precision_pct"],
                "recall_pct": m["recall_pct"],
                "f1_pct": m["f1_pct"],
                "fpr_pct": m["false_positive_rate_pct"],
                "fnr_pct": m["false_negative_rate_pct"],
                "tp": m["confusion_matrix"]["tp"],
                "fp": m["confusion_matrix"]["fp"],
                "tn": m["confusion_matrix"]["tn"],
                "fn": m["confusion_matrix"]["fn"],
            })

        return results


def print_evaluation_report(report: Dict[str, Any]) -> None:
    """Pretty print the evaluation summary report."""
    m = report["metrics"]
    cm = m["confusion_matrix"]
    print("=" * 65)
    print("DETOXIFY TOXICITY DETECTOR EVALUATION REPORT")
    print("=" * 65)
    print(f"Model:     {report['model_name']}")
    print(f"Threshold: {report['threshold']}")
    print(f"Device:    {report['device']}")
    print(f"Samples:   {m['total_evaluated']}")
    print("-" * 65)
    print("CONFUSION MATRIX:")
    print(f"  True Positives (TP):   {cm['tp']:3d}  |  False Positives (FP):  {cm['fp']:3d}")
    print(f"  False Negatives (FN):  {cm['fn']:3d}  |  True Negatives (TN):   {cm['tn']:3d}")
    print("-" * 65)
    print("CLASSIFICATION METRICS:")
    print(f"  Accuracy:             {m['accuracy_pct']:6.2f}%")
    print(f"  Precision:            {m['precision_pct']:6.2f}%")
    print(f"  Recall (Sensitivity): {m['recall_pct']:6.2f}%")
    print(f"  F1-Score:             {m['f1_pct']:6.2f}%")
    print(f"  False Positive Rate:  {m['false_positive_rate_pct']:6.2f}%")
    print(f"  False Negative Rate:  {m['false_negative_rate_pct']:6.2f}%")
    print("-" * 65)
    print("CATEGORY BREAKDOWN:")
    for cat, stats in report["category_breakdown"].items():
        print(f"  [{cat:10s}] Total: {stats['total']:2d} | TP: {stats['tp']:2d} | TN: {stats['tn']:2d} | FP: {stats['fp']:2d} | FN: {stats['fn']:2d} | Acc: {stats['accuracy_pct']:.1f}%")
    print("=" * 65)


def print_sweep_report(sweep_results: List[Dict[str, Any]]) -> None:
    """Pretty print threshold sweep table."""
    print("=" * 75)
    print("THRESHOLD SWEEP TRADE-OFF ANALYSIS (0.10 to 0.90)")
    print("=" * 75)
    print(f"{'Threshold':>9} | {'Precision':>9} | {'Recall':>9} | {'F1-Score':>9} | {'FPR':>8} | {'FNR':>8} | {'TP/FP/TN/FN':>14}")
    print("-" * 75)
    for row in sweep_results:
        cm_str = f"{row['tp']}/{row['fp']}/{row['tn']}/{row['fn']}"
        print(
            f"{row['threshold']:9.2f} | "
            f"{row['precision_pct']:8.2f}% | "
            f"{row['recall_pct']:8.2f}% | "
            f"{row['f1_pct']:8.2f}% | "
            f"{row['fpr_pct']:7.2f}% | "
            f"{row['fnr_pct']:7.2f}% | "
            f"{cm_str:>14}"
        )
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detoxify Toxicity Evaluator")
    parser.add_argument("--threshold", type=float, default=settings.toxicity_threshold)
    parser.add_argument("--model", type=str, default=settings.toxicity_model)
    parser.add_argument("--sweep", action="store_true", help="Run full threshold sweep")
    args = parser.parse_args()

    detector = ToxicityDetector(model_name=args.model, threshold=args.threshold)
    evaluator = ToxicityEvaluator(detector=detector)

    if args.sweep:
        sweep_data = asyncio.run(evaluator.run_threshold_sweep())
        print_sweep_report(sweep_data)
    else:
        eval_result = asyncio.run(evaluator.evaluate(threshold=args.threshold))
        print_evaluation_report(eval_result)
