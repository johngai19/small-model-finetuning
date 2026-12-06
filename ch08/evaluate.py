"""Chapter 8 - evaluation harness (also imported by ch06/ch10).

Tiers: any local HF model dir / adapter, plus the cloud tier via OpenRouter.
Scoring: JSON parse rate, exact match and field accuracy (shared_lib).
Usage:
  python evaluate.py --label base --model LiquidAI/LFM3-1.7B --out results/base.json
  python evaluate.py --label lora --model LiquidAI/LFM3-1.7B --adapter ../ch05/lora_small --out results/lora.json
  python evaluate.py --label cloud --cloud --out results/cloud.json
Cloud config: OPENROUTER_API_KEY, OPENROUTER_MODEL (default: first DeepSeek
Flash-class model found in the /models list is NOT assumed - set it explicitly).
"""
import argparse, json, os, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, SMALL_MODEL, load_jsonl, parse_json_loose, score_rows

def gen_local(model_id, adapter, rows, max_new=160, bs=8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(adapter or model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    outs = []
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        texts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for j in range(len(batch)):
            outs.append(tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs

def gen_cloud(rows):
    key = os.environ["OPENROUTER_API_KEY"]
    model = os.environ["OPENROUTER_MODEL"]
    outs = []
    for r in rows:
        body = json.dumps({"model": model, "messages": r["messages"][:2],
                           "temperature": 0, "max_tokens": 800}).encode()
        text = ""
        for attempt in range(3):
            try:
                req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                             headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read())
                text = data["choices"][0]["message"]["content"] or ""
                break
            except Exception as e:
                print(f"cloud request failed (attempt {attempt + 1}): {e}", flush=True)
        outs.append(text)
    return outs

def evaluate(model_id, adapter, cloud, limit=0):
    result = {}
    for task in ("extract", "tool"):
        rows = load_jsonl(DATA_DIR / f"{task}_eval.jsonl")
        if limit:
            rows = rows[:limit]
        t0 = time.time()
        texts = gen_cloud(rows) if cloud else gen_local(model_id, adapter, rows)
        dt = time.time() - t0
        preds = [parse_json_loose(t) for t in texts]
        m = score_rows(preds, [r["target"] for r in rows])
        m["seconds"] = round(dt, 1); m["s_per_item"] = round(dt / max(len(rows), 1), 2)
        result[task] = m
        result.setdefault("_raw", {})[task] = texts[:5]
        print(task, json.dumps(m, ensure_ascii=False))
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default=SMALL_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--cloud", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = evaluate(args.model, args.adapter, args.cloud, args.limit)
    res["label"] = args.label; res["model"] = "openrouter:" + os.environ.get("OPENROUTER_MODEL", "") if args.cloud else args.model
    res["adapter"] = args.adapter
    out = Path(args.out or (Path(__file__).parent / "results" / f"{args.label}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out)

if __name__ == "__main__":
    main()
