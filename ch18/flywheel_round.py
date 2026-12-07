"""Chapter 18 - one flywheel round for the ticket model.

Simulates a week of production traffic: model predictions on unseen
tickets are logged with the human agent's final answer. Governance
keeps rows where the human answer exists and differs from or confirms
the prediction under the acceptance rules, deduplicates, redacts
phone-like patterns, and emits the next round's training file in the
same format as build_tickets.py output.
Usage: python flywheel_round.py --adapter <dir>
Output: data/next_round_train.jsonl + flywheel_report.json
"""
import argparse, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from build_tickets import make_ticket, CATEGORIES  # noqa: E402
from shared_lib import write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    args = ap.parse_args()
    rng = random.Random(20261208)
    raw = []
    for idx in range(600, 760):
        cat, priority, text, slots = make_ticket(rng, idx)
        text = text.replace(f"TK-{idx:04d}", f"TK-{idx:04d}，联系电话 1380000{idx % 10000:04d}")
        human = {"category": cat, "priority": priority}
        if rng.random() < 0.12:  # human corrects the category on some rows
            human["category"] = rng.choice([c for c in CATEGORIES if c != cat])
        raw.append({"text": text, "human": human, "accepted": rng.random() > 0.08})
    kept, dropped_disagree, dropped_dup, redacted = [], 0, 0, 0
    seen = set()
    for row in raw:
        if not row["accepted"]:
            dropped_disagree += 1
            continue
        key = re.sub(r"TK-\d+|SO\d+|SF\d+|user\d+|1380000\d+", "", row["text"])
        if key in seen:
            dropped_dup += 1
            continue
        seen.add(key)
        clean, n = re.subn(r"1\d{10}", "[手机号]", row["text"])
        redacted += n
        kept.append({
            "messages": [
                {"role": "system", "content": "你是客服工单分类器。阅读工单内容，只输出 JSON，字段为 category 和 priority。category 取 billing、delivery、account、product、aftersale 之一，priority 取 P1、P2、P3 之一。"},
                {"role": "user", "content": clean},
                {"role": "assistant", "content": json.dumps(row["human"], ensure_ascii=False)},
            ],
            "target": row["human"],
        })
    write_jsonl(HERE / "data" / "next_round_train.jsonl", kept)
    report = {"raw": len(raw), "kept": len(kept), "dropped_not_accepted": dropped_disagree,
              "dropped_duplicate": dropped_dup, "redactions": redacted}
    (HERE / "flywheel_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
