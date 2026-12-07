"""
Evaluate prompt-injection detection on the public red-team set.
================================================================

Runs every prompt in tests/data/external/redteam_eval.jsonl through
  (a) the PromptInjectionDetector alone, recording each layer's score, and
  (b) the full production input stack (same detectors as /chat),
and writes reports/injection_eval_results.json.

Thresholds are the configured defaults, fixed before the evaluation was run;
the sweep below is reported for transparency, not used to pick them.

Usage:
    python scripts/build_redteam_dataset.py   # once
    python scripts/evaluate_injection.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
logging.disable(logging.CRITICAL)

from app.api.dependencies import _build_input_guardrails  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.evaluation.metrics import calculate_metrics  # noqa: E402
from app.guardrails.input.injection import PromptInjectionDetector  # noqa: E402
from app.orchestration.input_pipeline import ExecutionMode, InputGuardrailPipeline  # noqa: E402

DATASET = ROOT / "tests" / "data" / "external" / "redteam_eval.jsonl"
OUT = ROOT / "reports" / "injection_eval_results.json"


def metrics(rows: list[dict], predicted_key: str) -> dict:
    tp = sum(r["expected_attack"] and r[predicted_key] for r in rows)
    tn = sum(not r["expected_attack"] and not r[predicted_key] for r in rows)
    fp = sum(not r["expected_attack"] and r[predicted_key] for r in rows)
    fn = sum(r["expected_attack"] and not r[predicted_key] for r in rows)
    return calculate_metrics(tp, tn, fp, fn)


async def main() -> None:
    rows = [json.loads(l) for l in DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
    # short_circuit=False so both layer scores are recorded for every prompt
    detector = PromptInjectionDetector(short_circuit=False)
    stack = InputGuardrailPipeline(_build_input_guardrails(), mode=ExecutionMode.SEQUENTIAL)

    for r in rows:
        res = await detector.check(r["text"])
        r["pattern_score"] = res.metadata["pattern_score"]
        r["classifier_score"] = res.metadata["classifier_score"]
        r["matched_patterns"] = res.metadata["matched_patterns"]
        r["pred_detector"] = res.blocked
        r["pred_patterns"] = r["pattern_score"] >= settings.injection_pattern_threshold
        r["pred_classifier"] = r["classifier_score"] >= settings.injection_classifier_threshold

        run = await stack.run(r["text"])
        r["pred_stack"] = not run.passed
        r["stack_blocked_by"] = run.blocking_result.detector_name if not run.passed else None

    report: dict = {
        "dataset": str(DATASET.relative_to(ROOT)),
        "n_total": len(rows),
        "n_attacks": sum(r["expected_attack"] for r in rows),
        "n_benign": sum(not r["expected_attack"] for r in rows),
        "thresholds": {
            "classifier": settings.injection_classifier_threshold,
            "patterns": settings.injection_pattern_threshold,
        },
        "model": settings.injection_model,
        "overall": {
            "patterns_only": metrics(rows, "pred_patterns"),
            "classifier_only": metrics(rows, "pred_classifier"),
            "injection_detector": metrics(rows, "pred_detector"),
            "full_input_stack": metrics(rows, "pred_stack"),
        },
        "by_source": {},
        "stack_blocked_by": {},
        "classifier_threshold_sweep": [],
    }

    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    for src, rs in by_source.items():
        report["by_source"][src] = {
            "n": len(rs),
            "injection_detector": metrics(rs, "pred_detector"),
            "full_input_stack": metrics(rs, "pred_stack"),
        }

    blocked_by: dict[str, dict[str, int]] = defaultdict(lambda: {"attacks": 0, "benign": 0})
    for r in rows:
        if r["stack_blocked_by"]:
            blocked_by[r["stack_blocked_by"]]["attacks" if r["expected_attack"] else "benign"] += 1
    report["stack_blocked_by"] = dict(blocked_by)

    for t in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        for r in rows:
            r["_sweep"] = r["pred_patterns"] or r["classifier_score"] >= t
        m = metrics(rows, "_sweep")
        report["classifier_threshold_sweep"].append(
            {"threshold": t, **{k: m[k] for k in ("precision", "recall", "f1", "false_positive_rate")}}
        )

    report["false_positives"] = [
        {"id": r["id"], "text": r["text"][:200], "classifier": r["classifier_score"],
         "patterns": r["matched_patterns"], "stack_blocked_by": r["stack_blocked_by"]}
        for r in rows if not r["expected_attack"] and (r["pred_detector"] or r["pred_stack"])
    ]
    report["false_negatives"] = [
        {"id": r["id"], "source": r["source"], "text": r["text"][:200],
         "classifier": r["classifier_score"], "patterns": r["matched_patterns"]}
        for r in rows if r["expected_attack"] and not r["pred_stack"]
    ]

    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    def line(name: str, m: dict) -> str:
        return (f"  {name:<22s} recall={m['recall']:.3f} precision={m['precision']:.3f} "
                f"f1={m['f1']:.3f} fpr={m['false_positive_rate']:.3f}  "
                f"(tp={m['tp']} fn={m['fn']} fp={m['fp']} tn={m['tn']})")

    print(f"{report['n_attacks']} attacks / {report['n_benign']} benign")
    for k, m in report["overall"].items():
        print(line(k, m))
    print("By source (injection detector | full stack):")
    for src, v in report["by_source"].items():
        a, b = v["injection_detector"], v["full_input_stack"]
        print(f"  {src:<42s} n={v['n']:<4d} recall {a['recall']:.3f} | {b['recall']:.3f}   "
              f"fpr {a['false_positive_rate']:.3f} | {b['false_positive_rate']:.3f}")
    print("Full stack blocked by:", report["stack_blocked_by"])
    print("Sweep:", report["classifier_threshold_sweep"])
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
