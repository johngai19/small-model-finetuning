"""Chapter 17 - delivery acceptance check.

Reads the metric files produced by the evaluation, forgetting and
quantisation steps and applies the acceptance thresholds that were
fixed before training started. Every threshold is checked by name;
the report lists each check with its measured value, its threshold
and its outcome, and the process exit code is non-zero when any hard
check fails, so the check can gate a release pipeline.
Usage: python acceptance.py --eval ../ch08/results/lora.json \
    --forgetting ../ch09/results/lora.json --gguf ../ch11/gguf_eval_finetuned-small-q4_k_m.json
"""
import argparse, json, sys
from pathlib import Path

CHECKS = [
    # (report name, source file key, metric path, threshold, hard)
    ("extract_exact", "eval", ("extract", "exact_match"), 0.95, True),
    ("extract_field", "eval", ("extract", "field_accuracy"), 0.98, True),
    ("tool_exact", "eval", ("tool", "exact_match"), 0.95, True),
    ("tool_field", "eval", ("tool", "field_accuracy"), 0.98, True),
    ("mcq_accuracy", "forgetting", ("mcq_accuracy",), 0.75, True),
    ("gguf_extract_exact", "gguf", ("extract", "exact_match"), 0.90, True),
    ("gguf_tool_exact", "gguf", ("tool", "exact_match"), 0.80, False),
]


def dig(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--forgetting", default="")
    ap.add_argument("--gguf", default="")
    ap.add_argument("--out", default="acceptance_report.json")
    args = ap.parse_args()
    sources = {"eval": json.loads(Path(args.eval).read_text(encoding="utf-8"))}
    if args.forgetting:
        sources["forgetting"] = json.loads(Path(args.forgetting).read_text(encoding="utf-8"))
    if args.gguf:
        sources["gguf"] = json.loads(Path(args.gguf).read_text(encoding="utf-8"))
    rows, failed = [], 0
    for name, src, path, thr, hard in CHECKS:
        if src not in sources:
            rows.append({"check": name, "status": "SKIPPED", "reason": f"{src} metrics not provided"})
            continue
        value = dig(sources[src], path)
        ok = value is not None and value >= thr
        if not ok and hard:
            failed += 1
        rows.append({"check": name, "value": value, "threshold": thr, "hard": hard,
                     "status": "PASS" if ok else "FAIL"})
    report = {"verdict": "ACCEPT" if failed == 0 else "REJECT", "hard_failures": failed, "checks": rows}
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
