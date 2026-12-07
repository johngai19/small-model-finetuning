"""Chapter 7 - evaluate a preference-tuned adapter with the ch08 harness.

The ch05 SFT adapter is the starting point of every preference run, so
a preference-tuned adapter must be stacked on top of it at load time:
base -> SFT adapter -> preference adapter. Scores both eval sets.
Usage: python eval_adapter.py --pref-adapter orpo_adapter --out orpo_eval.json
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "ch08"))
from shared_lib import DATA_DIR, SMALL_MODEL, load_jsonl, parse_json_loose, score_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pref-adapter", required=True)
    ap.add_argument("--sft-adapter", default=str(CODE / "ch05" / "lora_small"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from evaluate import gen_local  # noqa: F401  (keeps harness import path warm)

    tok = AutoTokenizer.from_pretrained(args.sft_adapter)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    # Merge the SFT adapter into the base weights first: stacking a second
    # PeftModel would leave only the preference adapter active at inference.
    sft = PeftModel.from_pretrained(base, args.sft_adapter)
    merged = sft.merge_and_unload()
    pref_path = str(HERE / args.pref_adapter) if not Path(args.pref_adapter).is_absolute() else args.pref_adapter
    model = PeftModel.from_pretrained(merged, pref_path)
    model.eval()

    def gen(rows, max_new=160, bs=8):
        outs = []
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            texts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for j in range(len(batch)):
                outs.append(tok.decode(g[j][enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs

    result = {}
    for task in ("extract", "tool"):
        rows = load_jsonl(DATA_DIR / f"{task}_eval.jsonl")
        outs = gen(rows)
        result[task] = score_rows([parse_json_loose(o) for o in outs], [r["target"] for r in rows])
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
