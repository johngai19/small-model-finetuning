"""Chapter 10 - merge two task-specific LoRA adapters by weight averaging.

Trains (or reuses) one adapter per task is expensive; here the two adapters
are the ch06 extraction LoRA and the ch05 mixed LoRA restricted to tool data:
if ch10/tool_lora is missing it is trained first (short run). The merged
adapter is produced by averaging the LoRA A/B matrices key by key with
plain torch (the same arithmetic mergekit's linear mode performs), then
evaluated on both task eval sets with the ch08 harness.
Usage: python merge.py [--alpha 0.5] [--skip-train]
Output: ch10/merged_adapter/ + ch10/merge_eval.json
"""
import argparse, importlib.util, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from shared_lib import DATA_DIR, SMALL_MODEL, load_jsonl, parse_json_loose, score_rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of adapter A (extraction)")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--epochs", type=float, default=2.0)
    args = ap.parse_args()
    tool_adapter = HERE / "tool_lora"
    if not tool_adapter.exists() and not args.skip_train:
        subprocess.run([sys.executable, str(CODE / "ch05" / "train_lora.py"),
                        "--data", str(DATA_DIR / "tool_train.jsonl"),
                        "--epochs", str(args.epochs), "--out", str(tool_adapter)], check=True)
    extract_adapter = CODE / "ch06" / "lora_bf16"
    assert extract_adapter.exists(), "run ch06 first (needs ch06/lora_bf16)"
    assert tool_adapter.exists(), "tool adapter missing"

    import torch
    from safetensors.torch import load_file, save_file
    def load_adapter(p):
        return load_file(str(Path(p) / "adapter_model.safetensors"))
    A, B = load_adapter(extract_adapter), load_adapter(tool_adapter)
    keys = sorted(set(A) & set(B))
    print(f"shared adapter tensors: {len(keys)} (A-only {len(set(A)-set(B))}, B-only {len(set(B)-set(A))})")
    merged = {k: (args.alpha * A[k].float() + (1 - args.alpha) * B[k].float()).to(A[k].dtype) for k in keys}
    out_dir = HERE / "merged_adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    # reuse adapter config from A (same base, rank, target modules)
    (out_dir / "adapter_config.json").write_text((extract_adapter / "adapter_config.json").read_text())
    # copy tokenizer files so the merged adapter dir loads standalone
    import shutil
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        src = extract_adapter / fn
        if src.exists():
            shutil.copy(src, out_dir / fn)
    print("MERGED_OK", out_dir)

    spec = importlib.util.spec_from_file_location("ev", CODE / "ch08" / "evaluate.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    res = {"alpha": args.alpha}
    for task in ("extract", "tool"):
        rows = load_jsonl(DATA_DIR / f"{task}_eval.jsonl")
        texts = ev.gen_local(SMALL_MODEL, str(out_dir), rows)
        res[task] = score_rows([parse_json_loose(t) for t in texts], [r["target"] for r in rows])
        print(task, json.dumps(res[task], ensure_ascii=False))
    (HERE / "merge_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
