"""Chapter 13 - edge/CPU tier check: run both GGUF quant tiers on CPU only.

Designed for a plain CPU machine (no GPU). Records load success, wall time,
tokens/s and peak RSS for each tier on a fixed prompt set.
  python run_cpu.py --gguf-dir ../ch11/gguf_out
Output: ch13/cpu_results.json
"""
import argparse, json, resource, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, load_jsonl, parse_json_loose, score_rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-dir", default=str(Path(__file__).parent.parent / "ch11" / "gguf_out"))
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    from llama_cpp import Llama
    rows = load_jsonl(DATA_DIR / "extract_eval.jsonl")[:args.limit]
    results = {}
    for gguf in sorted(Path(args.gguf_dir).glob("*.gguf")):
        if "f16" in gguf.name:
            continue
        t0 = time.time()
        try:
            llm = Llama(model_path=str(gguf), n_ctx=1024, n_gpu_layers=0, verbose=False)
        except Exception as e:
            results[gguf.name] = {"load_ok": False, "error": str(e)[:200]}
            print(gguf.name, "LOAD FAILED", e)
            continue
        load_s = time.time() - t0
        preds, toks, gen_s = [], 0, 0.0
        for r in rows:
            t1 = time.time()
            out = llm.create_chat_completion(messages=r["messages"][:2], max_tokens=160, temperature=0)
            gen_s += time.time() - t1
            toks += out["usage"]["completion_tokens"]
            preds.append(parse_json_loose(out["choices"][0]["message"]["content"]))
        m = score_rows(preds, [r["target"] for r in rows])
        results[gguf.name] = {"load_ok": True, "size_mib": round(gguf.stat().st_size / 2**20, 1),
                              "load_s": round(load_s, 1), "gen_tokens_per_s": round(toks / max(gen_s, 1e-9), 2),
                              "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                              **m}
        print(gguf.name, json.dumps(results[gguf.name], ensure_ascii=False))
        del llm
    out = Path(__file__).parent / "cpu_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out)

if __name__ == "__main__":
    main()
