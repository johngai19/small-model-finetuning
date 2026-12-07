"""Chapter 18 - edge inference runner for the ticket model.

Loads a GGUF model with llama-cpp-python on a CPU-only machine and
scores a fixed prompt set, recording load time, generation throughput
and peak resident memory. Configuration comes from environment
variables (EDGE_GGUF, EDGE_THREADS, EDGE_LIMIT, EDGE_OUT); the model
file's sha256 is verified against EDGE_GGUF_SHA256 when that variable
is set, and a mismatch stops the run before loading. Log lines are
JSON, one per event, so the output can be collected by any log shipper.
Usage: EDGE_GGUF=model.gguf python edge_infer.py --task classify
"""
import argparse, hashlib, json, os, resource, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from shared_lib import load_jsonl, parse_json_loose, score_rows  # noqa: E402


def log(event, **kw):
    print(json.dumps({"event": event, **kw}, ensure_ascii=False), flush=True)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["classify", "reply"], default="classify")
    args = ap.parse_args()
    gguf = os.environ.get("EDGE_GGUF", "")
    if not gguf or not Path(gguf).exists():
        log("fatal", reason="EDGE_GGUF missing or file not found", value=gguf)
        sys.exit(2)
    expected = os.environ.get("EDGE_GGUF_SHA256", "")
    if expected:
        actual = sha256_of(gguf)
        if actual != expected:
            log("fatal", reason="sha256 mismatch", expected=expected, actual=actual)
            sys.exit(3)
        log("hash_ok", sha256=actual)
    threads = int(os.environ.get("EDGE_THREADS", "4"))
    limit = int(os.environ.get("EDGE_LIMIT", "20"))
    out_path = os.environ.get("EDGE_OUT", str(HERE / f"edge_{args.task}_results.json"))

    from llama_cpp import Llama
    t0 = time.time()
    llm = Llama(model_path=gguf, n_ctx=1024, n_threads=threads, verbose=False)
    load_s = time.time() - t0
    rows = load_jsonl(HERE / "data" / f"{args.task}_eval.jsonl")[:limit]
    preds, toks, gen_s = [], 0, 0.0
    for r in rows:
        t1 = time.time()
        out = llm.create_chat_completion(messages=r["messages"][:2], max_tokens=200, temperature=0)
        gen_s += time.time() - t1
        toks += out["usage"]["completion_tokens"]
        preds.append(parse_json_loose(out["choices"][0]["message"]["content"]))
    metrics = score_rows(preds, [r["target"] for r in rows])
    result = {"task": args.task, "n": len(rows), "threads": threads,
              "size_mib": round(Path(gguf).stat().st_size / 2**20, 1),
              "load_s": round(load_s, 1),
              "gen_tokens_per_s": round(toks / max(gen_s, 1e-9), 2),
              "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
              **metrics}
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log("done", **result)


if __name__ == "__main__":
    main()
