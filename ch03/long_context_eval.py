"""Chapter 3 - length generalisation probe.

Builds long prompts by concatenating three extraction documents into
one user message; the gold answer is the list of the three extraction
targets in document order. The training set never contains prompts of
this length (max full length 260 tokens), so the probe measures how
the base model and the LoRA model behave far outside the trained
length range, with and without a RoPE scaling factor on the base.
Usage: python long_context_eval.py [--rope-factor 2.0]
Output: ch03/long_context_results.json
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from shared_lib import DATA_DIR, EXTRACT_SYSTEM, SMALL_MODEL, load_jsonl, parse_json_loose, score_rows  # noqa: E402


def build_long_rows(n=20):
    rows = load_jsonl(DATA_DIR / "extract_eval.jsonl")
    out = []
    for i in range(0, n * 3, 3):
        trio = rows[i:i + 3]
        text = "\n".join(f"文档{j + 1}：{r['messages'][1]['content']}" for j, r in enumerate(trio))
        out.append({"messages": [
            {"role": "system", "content": EXTRACT_SYSTEM + "输入包含三份文档时，输出一个 JSON 数组，依次给出每份文档的抽取结果。"},
            {"role": "user", "content": text}],
            "target": [r["target"] for r in trio]})
    return out


def parse_list(text):
    t = text.strip()
    i, j = t.find("["), t.rfind("]")
    if i < 0 or j <= i:
        return None
    try:
        v = json.loads(t[i:j + 1])
        return v if isinstance(v, list) else None
    except Exception:
        return None


def score_long(preds, golds):
    parse = sum(1 for p in preds if isinstance(p, list)) / len(preds)
    flat_p, flat_g = [], []
    for p, g in zip(preds, golds):
        if isinstance(p, list):
            flat_p.extend(p[:len(g)])
            flat_g.extend(g[:len(p)])
    m = score_rows(flat_p, flat_g) if flat_p else {"json_parse_rate": 0.0, "exact_match": 0.0, "field_accuracy": 0.0}
    return {"list_parse": round(parse, 3), "exact_match": m["exact_match"], "field_accuracy": m["field_accuracy"]}


def gen(model_id, adapter, rows, rope_factor=0.0):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(adapter or model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if rope_factor:
        # LFM3 stores rope settings per layer type in config.rope_parameters;
        # switch every attention layer type to linear scaling in place.
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_id)
        for layer_type, params in (cfg.rope_parameters or {}).items():
            params["rope_type"] = "linear"
            params["factor"] = rope_factor
        kw["config"] = cfg
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda",
                                                 use_kernels=False, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    outs, lens = [], []
    for i in range(0, len(rows), 4):
        batch = rows[i:i + 4]
        texts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        lens.extend(enc["input_ids"].shape[1] for _ in batch)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)
        for j in range(len(batch)):
            outs.append(tok.decode(g[j][enc["input_ids"].shape[1]:], skip_special_tokens=True))
    del model
    return outs, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rope-factor", type=float, default=2.0)
    args = ap.parse_args()
    rows = build_long_rows()
    golds = [r["target"] for r in rows]
    result = {}
    for label, adapter, rope in (("base", None, 0.0),
                                 ("lora", str(CODE / "ch05" / "lora_small"), 0.0),
                                 ("lora_rope", str(CODE / "ch05" / "lora_small"), args.rope_factor)):
        outs, lens = gen(SMALL_MODEL, adapter, rows, rope)
        result[label] = {**score_long([parse_list(o) for o in outs], golds),
                         "prompt_tokens_max": max(lens)}
        print(label, json.dumps(result[label], ensure_ascii=False))
    (HERE / "long_context_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
