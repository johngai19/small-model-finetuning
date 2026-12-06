"""Chapter 14 - data flywheel: turn serving logs into the next training set.

Input: JSONL serving logs with {system, user, output, accepted} rows (the
demo log is synthesised from the ch08 base-model raw outputs plus gold rows).
Governance pipeline: JSON validation -> exact dedup -> PII redaction
(phone / ID-like numbers) -> quality filter (only rows whose output parses
and matches the recorded gold target, or human-accepted rows) -> task
rebalancing to a target ratio -> write next-round train file + report.
Usage: python flywheel.py [--log demo_log.jsonl] [--make-demo]
"""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, load_jsonl, parse_json_loose, write_jsonl

PHONE = re.compile(r"1[3-9]\d{9}")
IDCARD = re.compile(r"\d{17}[\dXx]")

def redact(text):
    return IDCARD.sub("[IDCARD]", PHONE.sub("[PHONE]", text))

def make_demo(path):
    rows = []
    for task in ("extract", "tool"):
        for r in load_jsonl(DATA_DIR / f"{task}_train.jsonl")[:60]:
            rows.append({"task": task, "system": r["messages"][0]["content"],
                         "user": r["messages"][1]["content"], "output": r["messages"][2]["content"],
                         "gold": r["target"], "accepted": True})
    # imperfect rows: corrupted outputs, a duplicate, and PII in user text
    for task in ("extract", "tool"):
        for r in load_jsonl(DATA_DIR / f"{task}_train.jsonl")[60:75]:
            bad = dict(r["target"]); k = next(iter(bad)); bad[k] = "错误值"
            rows.append({"task": task, "system": r["messages"][0]["content"],
                         "user": r["messages"][1]["content"] + " 联系电话 13800138000",
                         "output": json.dumps(bad, ensure_ascii=False), "gold": r["target"], "accepted": False})
    rows.append(rows[0])  # exact duplicate
    write_jsonl(path, rows)
    print("demo log rows:", len(rows))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(Path(__file__).parent / "demo_log.jsonl"))
    ap.add_argument("--make-demo", action="store_true")
    ap.add_argument("--target-ratio", type=float, default=0.5, help="target share of extract task")
    args = ap.parse_args()
    if args.make_demo:
        make_demo(Path(args.log))
    raw = load_jsonl(args.log)
    seen, kept, dropped = set(), [], Counter()
    for r in raw:
        key = (r["user"], r["output"])
        if key in seen:
            dropped["duplicate"] += 1; continue
        seen.add(key)
        pred = parse_json_loose(r["output"])
        if pred is None:
            dropped["unparseable"] += 1; continue
        if not r.get("accepted") and pred != r.get("gold"):
            dropped["quality_mismatch"] += 1; continue
        kept.append({"task": r["task"], "messages": [
            {"role": "system", "content": r["system"]},
            {"role": "user", "content": redact(r["user"])},
            {"role": "assistant", "content": json.dumps(pred, ensure_ascii=False)}],
            "target": pred})
    # rebalance: cap the majority task so extract share approaches target
    total = len(kept)
    counts, final = Counter(), []
    cap = {"extract": int(total * args.target_ratio), "tool": int(total * (1 - args.target_ratio))} if total else {}
    for r in kept:
        if counts[r["task"]] < cap.get(r["task"], total):
            final.append(r); counts[r["task"]] += 1
        else:
            dropped["rebalance_cap"] += 1
    out = Path(__file__).parent / "next_round_train.jsonl"
    write_jsonl(out, final)
    report = {"input_rows": len(raw), "kept": len(final), "by_task": dict(Counter(r["task"] for r in final)),
              "dropped": dict(dropped)}
    (Path(__file__).parent / "flywheel_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
