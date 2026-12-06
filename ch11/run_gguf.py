"""Chapter 11 - load a GGUF model with llama-cpp-python and run the tasks.

  python run_gguf.py --gguf gguf_out/finetuned-small-q4_k_m.gguf [--eval]
Without --eval it answers two demo prompts; with --eval it scores the first
N items of both eval sets (chat format is applied manually using the
tokenizer's template stored in the GGUF metadata by llama.cpp).
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, load_jsonl, parse_json_loose, score_rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--n-ctx", type=int, default=1024)
    args = ap.parse_args()
    from llama_cpp import Llama
    t0 = time.time()
    llm = Llama(model_path=args.gguf, n_ctx=args.n_ctx, verbose=False)
    print(f"loaded {args.gguf} in {time.time() - t0:.1f}s")
    def ask(system, user):
        out = llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=160, temperature=0)
        return out["choices"][0]["message"]["content"]
    if not args.eval:
        rows = load_jsonl(DATA_DIR / "extract_eval.jsonl")[:1] + load_jsonl(DATA_DIR / "tool_eval.jsonl")[:1]
        for r in rows:
            print("USER:", r["messages"][1]["content"][:80])
            print("MODEL:", ask(r["messages"][0]["content"], r["messages"][1]["content"]))
            print("GOLD :", r["messages"][2]["content"])
        return
    res = {}
    for task in ("extract", "tool"):
        rows = load_jsonl(DATA_DIR / f"{task}_eval.jsonl")[:args.limit]
        t0 = time.time()
        preds = [parse_json_loose(ask(r["messages"][0]["content"], r["messages"][1]["content"])) for r in rows]
        res[task] = score_rows(preds, [r["target"] for r in rows])
        res[task]["seconds"] = round(time.time() - t0, 1)
        print(task, json.dumps(res[task], ensure_ascii=False))
    out = Path(__file__).parent / f"gguf_eval_{Path(args.gguf).stem}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out)

if __name__ == "__main__":
    main()
