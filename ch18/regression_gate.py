"""Chapter 18 - regression gate for continuous fine-tuning.

Compares a candidate model's metrics against the currently deployed
model's metrics on the frozen eval sets. The gate has hard rules
(any violation blocks release) and soft rules (violations require a
written waiver recorded in the gate report).
Usage: python regression_gate.py --base base_metrics.json --cand cand_metrics.json --out gate_report.json
"""
import argparse, json
from pathlib import Path

HARD = [("classify.joint_acc", 0.02), ("reply.parse", 0.0), ("reply.slot_recall", 0.02)]
SOFT = [("classify.category_acc", 0.01), ("reply.token_f1", 0.01)]


def dig(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", default="gate_report.json")
    args = ap.parse_args()
    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.cand).read_text(encoding="utf-8"))
    hard_fail, soft_fail, deltas = [], [], {}
    for path, tol in HARD + SOFT:
        delta = round(dig(cand, path) - dig(base, path), 4)
        deltas[path] = delta
        if delta < -tol:
            (hard_fail if (path, tol) in HARD else soft_fail).append({"metric": path, "delta": delta, "tolerance": tol})
    verdict = "BLOCK" if hard_fail else ("WAIVER_REQUIRED" if soft_fail else "PASS")
    report = {"verdict": verdict, "deltas": deltas, "hard_failures": hard_fail, "soft_failures": soft_fail}
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
