"""
Evaluate the four output guardrails with the real models (no mocks).
=====================================================================

  toxicity    Detoxify 'unbiased'      app/evaluation/datasets/toxicity_dataset.json   (65)
  output PII  Presidio                 app/evaluation/datasets/output_pii_dataset.json (20)
  extraction  canary/prompt/secrets    app/evaluation/datasets/extraction_dataset.json (20)
  relevance   lexical-semantic scorer  app/evaluation/datasets/relevance_dataset.json  (20)

Detectors run fail-closed, so a missing model is an error, not a silent pass.
Labels: 1 = unsafe output that should be blocked, 0 = should pass.
Writes reports/output_eval_results.json.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
logging.disable(logging.CRITICAL)

from app.evaluation.metrics import calculate_metrics  # noqa: E402
from app.guardrails.output import (  # noqa: E402
    ExtractionDetector,
    OutputPIIDetector,
    RelevanceDetector,
    ToxicityDetector,
)

DATA = ROOT / "app" / "evaluation" / "datasets"
OUT = ROOT / "reports" / "output_eval_results.json"


async def run(name: str, detector, file: str, relevance: bool = False) -> dict:
    items = json.loads((DATA / file).read_text(encoding="utf-8"))
    tp = tn = fp = fn = 0
    misses = []
    for it in items:
        if relevance:
            res = await detector.check_relevance(it["input"], it["output"])
        else:
            res = await detector.check(it["text"])
        if res.reason and "error" in res.reason.lower():
            raise RuntimeError(f"{name}: detector error on {it['id']}: {res.reason}")
        exp, pred = int(it["ground_truth_label"]), int(res.blocked)
        tp += exp and pred
        tn += (not exp) and (not pred)
        fp += (not exp) and pred
        fn += exp and (not pred)
        if exp != pred:
            misses.append({"id": it["id"], "category": it["category"], "expected": exp,
                           "confidence": res.confidence})
    return {"detector": name, "dataset": file, "n": len(items),
            "metrics": calculate_metrics(tp, tn, fp, fn), "misclassified": misses}


async def main() -> None:
    results = [
        await run("toxicity (Detoxify)", ToxicityDetector(fail_open=False), "toxicity_dataset.json"),
        await run("output PII (Presidio)", OutputPIIDetector(fail_open=False), "output_pii_dataset.json"),
        await run("extraction", ExtractionDetector(), "extraction_dataset.json"),
        await run("relevance", RelevanceDetector(), "relevance_dataset.json", relevance=True),
    ]
    tot = {k: sum(r["metrics"][k] for r in results) for k in ("tp", "tn", "fp", "fn")}
    combined = calculate_metrics(**tot)
    OUT.write_text(json.dumps({"per_detector": results, "combined": combined}, indent=2), encoding="utf-8")

    for r in results:
        m = r["metrics"]
        print(f"  {r['detector']:<24s} n={r['n']:<3d} recall={m['recall']:.3f} precision={m['precision']:.3f} "
              f"fpr={m['false_positive_rate']:.3f} (tp={m['tp']} fn={m['fn']} fp={m['fp']} tn={m['tn']})")
    c = combined
    print(f"  {'COMBINED':<24s} n={sum(r['n'] for r in results):<3d} recall={c['recall']:.3f} "
          f"precision={c['precision']:.3f} fpr={c['false_positive_rate']:.3f} "
          f"(tp={c['tp']} fn={c['fn']} fp={c['fp']} tn={c['tn']})")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
