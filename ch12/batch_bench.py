"""Chapter 12 - batch-size throughput bench on the merged model.

Runs the mixed eval prompts through direct transformers generation at
batch sizes 1, 4 and 8 on the GPU and records total wall time, mean
per-request latency and requests per second. This is the raw engine
number underneath the serving frameworks compared in the chapter.
Usage: python batch_bench.py [--limit 40]
Output: ch12/batch_bench.json
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from shared_lib import DATA_DIR, SMALL_MODEL, load_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--model", default=str(CODE / "ch05" / "lora_small_merged"))
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = (load_jsonl(DATA_DIR / "extract_eval.jsonl") + load_jsonl(DATA_DIR / "tool_eval.jsonl"))[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model.eval()
    texts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in rows]
    result = {}
    for bs in (1, 4, 8):
        t0 = time.time()
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        dt = time.time() - t0
        result[f"bs{bs}"] = {"total_s": round(dt, 2), "mean_latency_s": round(dt / len(texts), 3),
                             "req_per_s": round(len(texts) / dt, 2)}
        print(f"bs{bs}", json.dumps(result[f"bs{bs}"]))
    (HERE / "batch_bench.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
