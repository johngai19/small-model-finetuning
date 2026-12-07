"""Chapter 7 - short KTO run on top of the ch05 LoRA adapter.

KTO consumes binary desirability labels instead of pairs. The dataset
is derived from the same preferences.jsonl: every chosen completion
becomes a desirable example, every rejected completion an undesirable
one, so KTO sees exactly the same signal as DPO and ORPO in this book.
Usage: python train_kto.py [--steps N]
Output: ch07/kto_adapter/ with train_meta.json
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import SMALL_MODEL, load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=SMALL_MODEL)
    ap.add_argument("--sft-adapter", default=str(Path(__file__).parent.parent / "ch05" / "lora_small"))
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--out", default=str(Path(__file__).parent / "kto_adapter"))
    args = ap.parse_args()
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import KTOConfig, KTOTrainer

    rows = load_jsonl(Path(__file__).parent / "preferences.jsonl")
    flat = []
    for r in rows:
        flat.append({"prompt": r["prompt"], "completion": r["chosen"], "label": True})
        flat.append({"prompt": r["prompt"], "completion": r["rejected"], "label": False})
    ds = Dataset.from_list(flat)
    tok = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)
    cfg = KTOConfig(output_dir=args.out, per_device_train_batch_size=2, gradient_accumulation_steps=4,
                    max_steps=args.max_steps, learning_rate=5e-5, beta=0.1, logging_steps=5,
                    save_strategy="no", bf16=True, max_length=512, report_to=[], seed=20261206)
    trainer = KTOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    t0 = time.time()
    result = trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    meta = {"base": args.base, "sft_adapter": args.sft_adapter, "examples": len(ds),
            "max_steps": args.max_steps, "train_loss": result.training_loss,
            "train_runtime_s": round(time.time() - t0, 1),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    Path(args.out, "train_meta.json").write_text(json.dumps(meta, indent=2))
    print("TRAIN_META", json.dumps(meta))


if __name__ == "__main__":
    main()
