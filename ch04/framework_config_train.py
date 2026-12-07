"""Chapter 4 - framework-style training driven by one config file.

Training frameworks such as LLaMA-Factory, Axolotl and Unsloth all
reduce a run to a declarative config plus a command. This script keeps
exactly that shape on top of the book's locked TRL stack: every
training decision lives in a YAML file, the command line only names
the file, and the resolved config is written next to the adapter so a
run can be reproduced from its config alone.
Usage: python framework_config_train.py --config configs/llamafactory_style.yaml
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from shared_lib import load_jsonl  # noqa: E402


def load_config(path):
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        cfg = {}
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith("#") and ":" in line:
                k, v = line.split(":", 1)
                cfg[k.strip()] = v.strip().strip("'\"")
        return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    model_id = cfg.get("model_name_or_path", "LiquidAI/LFM3-1.7B")
    data_path = cfg.get("dataset_path", str(CODE / "ch02" / "data" / "mixed_train.jsonl"))
    out = cfg.get("output_dir", str(HERE / "framework_out"))
    rows = load_jsonl(data_path)
    limit = int(cfg.get("limit", 0))
    if limit:
        rows = rows[:limit]
    ds = Dataset.from_list([{"messages": r["messages"]} for r in rows])
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    lora = LoraConfig(r=int(cfg.get("lora_rank", 16)), lora_alpha=int(cfg.get("lora_alpha", 32)),
                      lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    sft = SFTConfig(output_dir=out, per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
                    gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 4)),
                    num_train_epochs=float(cfg.get("num_train_epochs", 1)),
                    learning_rate=float(cfg.get("learning_rate", 1e-4)), logging_steps=10,
                    save_strategy="no", bf16=True, max_length=int(cfg.get("max_length", 512)),
                    report_to=[], seed=int(cfg.get("seed", 20261206)))
    trainer = SFTTrainer(model=model, args=sft, train_dataset=ds, peft_config=lora, processing_class=tok)
    t0 = time.time()
    result = trainer.train()
    trainer.save_model(out)
    tok.save_pretrained(out)
    meta = {"config_file": str(args.config), "resolved_config": {k: str(v) for k, v in cfg.items()},
            "train_loss": result.training_loss, "train_runtime_s": round(time.time() - t0, 1),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    Path(out, "train_meta.json").write_text(json.dumps(meta, indent=2))
    print("TRAIN_META", json.dumps(meta))


if __name__ == "__main__":
    main()
