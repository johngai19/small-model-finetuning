"""Chapter 18 - evaluate the multi-task ticket model.

Classification is scored by exact match on category, on priority and on
both fields jointly. Reply generation is scored by JSON parse rate and
by token-level F1 against the gold reply, plus a slot check: the gold
order / waybill / account / version strings must appear in the reply
when the template requires them.
Usage: python evaluate_tickets.py --adapter <dir> --out results.json
"""
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from shared_lib import SMALL_MODEL, load_jsonl, parse_json_loose


def tok_f1(pred, gold):
    p, g = list(pred), list(gold)
    if not p or not g:
        return 0.0
    from collections import Counter
    inter = sum((Counter(p) & Counter(g)).values())
    if inter == 0:
        return 0.0
    prec, rec = inter / len(p), inter / len(g)
    return 2 * prec * rec / (prec + rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", default=str(HERE / "results.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.adapter)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    def gen(rows, max_new):
        outs = []
        for i in range(0, len(rows), 8):
            batch = rows[i:i + 8]
            texts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for j in range(len(batch)):
                outs.append(tok.decode(g[j][enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs

    result = {}
    crows = load_jsonl(HERE / "data" / "classify_eval.jsonl")
    if args.limit:
        crows = crows[:args.limit]
    preds = [parse_json_loose(t) for t in gen(crows, 40)]
    cat_ok = sum(1 for p, r in zip(preds, crows) if p and p.get("category") == r["target"]["category"])
    pri_ok = sum(1 for p, r in zip(preds, crows) if p and p.get("priority") == r["target"]["priority"])
    both_ok = sum(1 for p, r in zip(preds, crows) if p and p.get("category") == r["target"]["category"] and p.get("priority") == r["target"]["priority"])
    n = len(crows)
    result["classify"] = {"n": n, "parse": round(sum(1 for p in preds if p) / n, 3),
                          "category_acc": round(cat_ok / n, 3), "priority_acc": round(pri_ok / n, 3),
                          "joint_acc": round(both_ok / n, 3)}

    rrows = load_jsonl(HERE / "data" / "reply_eval.jsonl")
    if args.limit:
        rrows = rrows[:args.limit]
    rpreds = [parse_json_loose(t) for t in gen(rrows, 220)]
    f1s, slot_hits, slot_total = [], 0, 0
    for p, r in zip(rpreds, rrows):
        gold = r["target"]["reply"]
        text = p.get("reply", "") if p else ""
        f1s.append(tok_f1(text, gold))
        for token in re.findall(r"(SO\d+|SF\d+|user\d+|\d+\.\d+\.\d+)", gold):
            slot_total += 1
            if token in text:
                slot_hits += 1
    m = len(rrows)
    result["reply"] = {"n": m, "parse": round(sum(1 for p in rpreds if p) / m, 3),
                       "token_f1": round(sum(f1s) / m, 3),
                       "slot_recall": round(slot_hits / max(slot_total, 1), 3)}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
