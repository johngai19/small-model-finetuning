"""Chapter 6 - QLoRA vs plain LoRA on the same task, same data, same eval.

Trains two adapters on the extraction training split only (small, fast):
  A) LoRA  (bf16 base)   B) QLoRA (4-bit NF4 base)
then evaluates both with the ch08 harness on extract_eval.
Usage: python compare_quant.py [--epochs 2] [--limit-train N]
Output: ch06/comparison.json
"""
import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from shared_lib import DATA_DIR

def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--limit-train", type=int, default=0)
    args = ap.parse_args()
    py = sys.executable
    data = str(DATA_DIR / "extract_train.jsonl")
    for name, extra in (("lora_bf16", []), ("qlora_nf4", ["--qlora"])):
        cmd = [py, str(CODE / "ch05" / "train_lora.py"), "--data", data,
               "--epochs", str(args.epochs), "--out", str(HERE / name)] + extra
        if args.limit_train:
            cmd += ["--limit", str(args.limit_train)]
        run(cmd)
    sys.path.insert(0, str(CODE / "ch08"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("ev", CODE / "ch08" / "evaluate.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    from shared_lib import SMALL_MODEL, load_jsonl, parse_json_loose, score_rows
    rows = load_jsonl(DATA_DIR / "extract_eval.jsonl")
    out = {}
    for name in ("lora_bf16", "qlora_nf4"):
        texts = ev.gen_local(SMALL_MODEL, str(HERE / name), rows)
        out[name] = score_rows([parse_json_loose(t) for t in texts], [r["target"] for r in rows])
        meta = json.loads((HERE / name / "train_meta.json").read_text())
        out[name]["peak_gpu_mem_gb"] = meta["peak_gpu_mem_gb"]
        out[name]["train_loss"] = meta["train_loss"]
        print(name, json.dumps(out[name], ensure_ascii=False))
    (HERE / "comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", HERE / "comparison.json")

if __name__ == "__main__":
    main()
