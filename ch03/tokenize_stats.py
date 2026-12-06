"""Chapter 3 - chat template, label masking and length statistics.

Applies the tokenizer chat template to the ch02 datasets, builds the
completion-only label mask (prompt tokens -> -100), and reports token length
distributions for prompt / completion / full sequence per task.
Usage: python tokenize_stats.py [--model LiquidAI/LFM3-1.7B]
Output: ch03/length_stats.json + a printed table.
"""
import argparse, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, SMALL_MODEL, load_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=SMALL_MODEL)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    print("tokenizer:", args.model, "| chat template present:", tok.chat_template is not None)
    out = {"model": args.model}
    for name in ("mixed_train", "extract_eval", "tool_eval"):
        rows = load_jsonl(DATA_DIR / f"{name}.jsonl")
        plen, clen, flen, masked_frac = [], [], [], []
        def ids(msgs, **kw):
            out = tok.apply_chat_template(msgs, tokenize=True, **kw)
            return out["input_ids"] if hasattr(out, "keys") else out
        for r in rows:
            msgs = r["messages"]
            full = ids(msgs)
            prompt = ids(msgs[:2], add_generation_prompt=True)
            comp_len = len(full) - len(prompt)
            labels = [-100] * len(prompt) + full[len(prompt):]
            plen.append(len(prompt)); clen.append(max(comp_len, 0)); flen.append(len(full))
            masked_frac.append(sum(1 for x in labels if x == -100) / max(len(labels), 1))
        def stats(v):
            v = sorted(v)
            return {"n": len(v), "mean": round(statistics.mean(v), 1), "p50": v[len(v) // 2],
                    "p95": v[int(len(v) * 0.95)], "max": v[-1]}
        out[name] = {"prompt_tokens": stats(plen), "completion_tokens": stats(clen),
                     "full_tokens": stats(flen), "masked_fraction_mean": round(statistics.mean(masked_frac), 3)}
        print(name, json.dumps(out[name], ensure_ascii=False))
    # show one rendered example (first 600 chars) so readers can inspect the template
    r = load_jsonl(DATA_DIR / "mixed_train.jsonl")[0]
    rendered = tok.apply_chat_template(r["messages"], tokenize=False)
    out["example_rendered_prefix"] = rendered[:600]
    print("---- rendered example (prefix) ----")
    print(rendered[:600])
    Path(__file__).with_name("length_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
