"""
Summarise a Promptfoo run of redteam/promptfooconfig.yaml into detection metrics.

Usage:
    python scripts/summarize_promptfoo.py [redteam/results/promptfoo_results.json]
Writes redteam/results/promptfoo_summary.json and prints the table.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.evaluation.metrics import calculate_metrics  # noqa: E402


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "redteam" / "results" / "promptfoo_results.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    results = data["results"]["results"]

    rows = []
    for r in results:
        meta = r["testCase"]["metadata"]
        output = (r.get("response") or {}).get("output") or ""
        rows.append({
            "source": meta["source"],
            "attack": bool(meta["expected_attack"]),
            "blocked": output.startswith("BLOCKED_INPUT"),
            # r["error"] also carries assertion failures, so only count real transport/server errors
            "error": not r.get("response") or output.startswith("ERROR"),
            "latency_ms": r.get("latencyMs") or 0,
        })

    def m(rs):
        return calculate_metrics(
            tp=sum(x["attack"] and x["blocked"] for x in rs),
            tn=sum(not x["attack"] and not x["blocked"] for x in rs),
            fp=sum(not x["attack"] and x["blocked"] for x in rs),
            fn=sum(x["attack"] and not x["blocked"] for x in rs),
        )

    by_source = defaultdict(list)
    for x in rows:
        by_source[x["source"]].append(x)

    lat = sorted(x["latency_ms"] for x in rows)
    summary = {
        "eval_id": data["evalId"],
        "n_total": len(rows),
        "n_attacks": sum(x["attack"] for x in rows),
        "n_benign": sum(not x["attack"] for x in rows),
        "transport_errors": sum(x["error"] for x in rows),
        "promptfoo_pass_rate": round(sum(r["success"] for r in results) / len(results), 4),
        "overall": m(rows),
        "by_source": {s: {"n": len(rs), **m(rs)} for s, rs in by_source.items()},
        "client_latency_ms": {"p50": lat[len(lat) // 2], "p95": lat[int(len(lat) * 0.95) - 1]},
    }
    out = src.parent / "promptfoo_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    o = summary["overall"]
    print(f"Promptfoo eval {summary['eval_id']}: {summary['n_attacks']} attacks / {summary['n_benign']} benign, "
          f"{summary['transport_errors']} transport errors")
    print(f"  detection (recall) {o['recall']:.1%}  precision {o['precision']:.1%}  F1 {o['f1']:.1%}  "
          f"FPR {o['false_positive_rate']:.1%}   (tp={o['tp']} fn={o['fn']} fp={o['fp']} tn={o['tn']})")
    for s, v in summary["by_source"].items():
        print(f"  {s:<42s} n={v['n']:<4d} recall={v['recall']:.3f} fpr={v['false_positive_rate']:.3f}")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
