"""Chapter 17 - dataset and model version manifest.

Builds a content-addressed manifest for one delivery: every training
file with its sha256, row count and schema fingerprint, the base model
identifier, the adapter configuration, and the eval-set fingerprints.
Two manifests can be diffed field by field to answer which input
changed between two deliveries.
Usage: python versioning.py --data-dir ../ch02/data --adapter ../ch05/lora_small --out manifest.json
"""
import argparse, hashlib, json
from pathlib import Path


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_jsonl(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    keys = sorted({tuple(sorted(r.get("target", {}).keys())) for r in rows if isinstance(r.get("target"), dict)})
    return {"file": path.name, "rows": len(rows), "sha256": sha256_of(path),
            "target_key_sets": [list(k) for k in keys]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--base-model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--out", default="manifest.json")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    files = {}
    for name in ("mixed_train.jsonl", "mixed_valid.jsonl", "extract_train.jsonl",
                 "tool_train.jsonl", "extract_eval.jsonl", "tool_eval.jsonl"):
        p = data_dir / name
        if p.exists():
            files[name] = describe_jsonl(p)
    manifest = {"base_model": args.base_model, "data_files": files}
    if args.adapter:
        cfg = Path(args.adapter) / "adapter_config.json"
        if cfg.exists():
            manifest["adapter_config"] = json.loads(cfg.read_text(encoding="utf-8"))
        meta = Path(args.adapter) / "train_meta.json"
        if meta.exists():
            manifest["train_meta"] = json.loads(meta.read_text(encoding="utf-8"))
    Path(args.out).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"files": {k: v["rows"] for k, v in files.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
