"""Chapter 16 - end-to-end project: data -> LoRA -> eval -> GGUF -> Ollama.

Fast track (small slices) so the whole chain can be re-run in one sitting:
  python run_all.py [--epochs 1] [--limit-train 96] [--limit-eval 12]
Steps are subprocess calls into the earlier chapters' scripts; every step
must exit 0 or the chain stops and reports which step failed.
After the chain, if the `ollama` CLI is present, the Q4_K_M GGUF is imported
as model `finetuned-small-e2e` and called once.
"""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent

def step(name, cmd):
    print(f"\n=== STEP {name}: {' '.join(map(str, cmd))}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"STEP {name} FAILED rc={r.returncode}")
        sys.exit(r.returncode)
    print(f"=== STEP {name} OK in {time.time() - t0:.0f}s")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--limit-train", type=int, default=96)
    ap.add_argument("--limit-eval", type=int, default=12)
    args = ap.parse_args()
    py = sys.executable
    work = HERE / "e2e"
    work.mkdir(exist_ok=True)
    step("data", [py, str(CODE / "ch02" / "build_data.py")])
    step("lora", [py, str(CODE / "ch05" / "train_lora.py"), "--epochs", str(args.epochs),
                  "--limit", str(args.limit_train), "--merge", "--out", str(work / "lora")])
    step("eval", [py, str(CODE / "ch08" / "evaluate.py"), "--label", "e2e_lora",
                  "--model", str(work / "lora_merged"), "--limit", str(args.limit_eval),
                  "--out", str(work / "eval_e2e.json")])
    step("gguf", [py, str(CODE / "ch11" / "convert_gguf.py"), "--model", str(work / "lora_merged"),
                  "--outdir", str(work / "gguf"), "--name", "e2e-small"])
    step("gguf_load", [py, str(CODE / "ch11" / "run_gguf.py"),
                       "--gguf", str(work / "gguf" / "e2e-small-q4_k_m.gguf")])
    if shutil.which("ollama"):
        modelfile = work / "Modelfile"
        modelfile.write_text(f"FROM {work / 'gguf' / 'e2e-small-q4_k_m.gguf'}\nPARAMETER temperature 0\n")
        step("ollama_create", ["ollama", "create", "finetuned-small-e2e", "-f", str(modelfile)])
        step("ollama_run", ["ollama", "run", "finetuned-small-e2e",
                            "HY-K55 的润滑油更换周期是多少？只输出 JSON"])
    else:
        print("ollama CLI not found - skipping Ollama import step")
    summary = {"epochs": args.epochs, "limit_train": args.limit_train,
               "eval": json.loads((work / "eval_e2e.json").read_text())}
    (work / "e2e_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nE2E DONE", json.dumps({k: summary["eval"][k] for k in ("extract", "tool")}, ensure_ascii=False))

if __name__ == "__main__":
    main()
