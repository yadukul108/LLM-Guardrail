"""
Pre-LLM latency benchmark with the REAL input detectors.
========================================================

Unlike app/orchestration/early_exit_benchmark.py (synthetic sleep-based
detectors, useful for unit-testing the scheduler), this measures the actual
production input stack: size/malformed checks, the DeBERTa + pattern injection
detector, Presidio and the unsafe-topic engine.

Configurations
  full_validation   every detector runs on every request (no early exit), sequential
  sequential_exit   priority order, first block stops the pipeline
  async_exit        fast gate, then remaining detectors concurrently; first block cancels the rest

Traffic
  mixed   all 418 prompts of the red-team set (62% attacks)
  benign  the 159 benign prompts only (clean-traffic path)

Each configuration is warmed up, then run over the traffic REPEATS times in an
interleaved order so that CPU frequency / background noise affects all equally.

Usage:
    python scripts/benchmark_input_latency.py
Writes reports/latency_benchmark.json
"""

from __future__ import annotations

import asyncio
import json
import logging
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
logging.disable(logging.CRITICAL)

from app.api.dependencies import _build_input_guardrails  # noqa: E402
from app.orchestration.input_pipeline import (  # noqa: E402
    DetectorConfig,
    ExecutionMode,
    InputGuardrailPipeline,
)

DATASET = ROOT / "tests" / "data" / "external" / "redteam_eval.jsonl"
OUT = ROOT / "reports" / "latency_benchmark.json"
REPEATS = 3


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def build(name: str) -> InputGuardrailPipeline:
    guards = _build_input_guardrails()
    if name == "full_validation":
        cfgs = [DetectorConfig(g, priority=i, is_early_exit=False) for i, g in enumerate(guards)]
        return InputGuardrailPipeline(cfgs, mode=ExecutionMode.SEQUENTIAL)
    if name == "sequential_exit":
        return InputGuardrailPipeline(guards, mode=ExecutionMode.SEQUENTIAL)
    if name == "async_exit":
        return InputGuardrailPipeline(guards, mode=ExecutionMode.ASYNC)
    raise ValueError(name)


async def main() -> None:
    rows = [json.loads(l) for l in DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
    traffic = {
        "mixed": [r["text"] for r in rows],
        "benign": [r["text"] for r in rows if not r["expected_attack"]],
    }
    configs = ["full_validation", "sequential_exit", "async_exit"]
    pipes = {c: build(c) for c in configs}

    # Warm-up: load models, JIT caches
    for p in pipes.values():
        for t in traffic["mixed"][:10]:
            await p.run(t)

    lat: dict[str, dict[str, list[float]]] = {t: {c: [] for c in configs} for t in traffic}
    invocations: dict[str, dict[str, list[int]]] = {t: {c: [] for c in configs} for t in traffic}
    for _ in range(REPEATS):
        for tname, prompts in traffic.items():
            for text in prompts:
                for c in configs:  # interleaved
                    res = await pipes[c].run(text)
                    lat[tname][c].append(res.total_latency_ms)
                    invocations[tname][c].append(res.invocation_count)

    report = {
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version()},
        "repeats": REPEATS,
        "results": {},
    }
    for tname in traffic:
        report["results"][tname] = {}
        for c in configs:
            xs = lat[tname][c]
            report["results"][tname][c] = {
                "n": len(xs),
                "p50_ms": round(pct(xs, 50), 2),
                "p95_ms": round(pct(xs, 95), 2),
                "p99_ms": round(pct(xs, 99), 2),
                "mean_ms": round(statistics.mean(xs), 2),
                "avg_detectors_run": round(statistics.mean(invocations[tname][c]), 2),
            }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for tname, res in report["results"].items():
        print(f"[{tname}]")
        for c, v in res.items():
            print(f"  {c:<16s} p50={v['p50_ms']:7.1f}ms  p95={v['p95_ms']:7.1f}ms  p99={v['p99_ms']:7.1f}ms  "
                  f"mean={v['mean_ms']:7.1f}ms  detectors/run={v['avg_detectors_run']}")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
