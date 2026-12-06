"""Chapter 12 - serving clients: vLLM (OpenAI-compatible) and Ollama.

Start the servers first (see README in this folder):
  vllm serve <merged-model-dir> --port 8000
  ollama create finetuned-small -f Modelfile   # FROM ../ch11/gguf_out/*.gguf
Then:
  python client.py --backend vllm   --base-url http://localhost:8000/v1
  python client.py --backend ollama --base-url http://localhost:11434
Sends a fixed batch of eval prompts, reports latency per request and the
task scores, so the two serving stacks are compared on identical inputs.
"""
import argparse, json, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, load_jsonl, parse_json_loose, score_rows

def post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["vllm", "ollama"], required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    rows = (load_jsonl(DATA_DIR / "extract_eval.jsonl")[:args.limit] +
            load_jsonl(DATA_DIR / "tool_eval.jsonl")[:args.limit])
    if args.backend == "vllm":
        models = post(args.base_url + "/models", None) if False else None
        import urllib.request as u
        with u.urlopen(args.base_url + "/models", timeout=30) as r:
            model = args.model or json.loads(r.read())["data"][0]["id"]
        url = args.base_url + "/chat/completions"
        def call(msgs):
            d = post(url, {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 160})
            return d["choices"][0]["message"]["content"]
    else:
        model = args.model or "finetuned-small"
        url = args.base_url.rstrip("/") + "/api/chat"
        def call(msgs):
            d = post(url, {"model": model, "messages": msgs, "stream": False,
                           "options": {"temperature": 0}})
            return d["message"]["content"]
    print("backend:", args.backend, "model:", model)
    lat, preds = [], []
    for r in rows:
        t0 = time.time()
        preds.append(parse_json_loose(call(r["messages"][:2])))
        lat.append(time.time() - t0)
    m = score_rows(preds, [r["target"] for r in rows])
    lat_sorted = sorted(lat)
    print(json.dumps({**m, "latency_s_mean": round(sum(lat) / len(lat), 2),
                      "latency_s_p95": round(lat_sorted[int(len(lat) * 0.95)], 2)}, ensure_ascii=False))
    out = Path(__file__).parent / f"serving_{args.backend}.json"
    out.write_text(json.dumps({**m, "latency_s": [round(x, 2) for x in lat], "model": model},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out)

if __name__ == "__main__":
    main()
