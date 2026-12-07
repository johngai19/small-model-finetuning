"""Chapter 7 - short ORPO run on top of the ch05 LoRA adapter.

ORPO folds the preference term into the SFT loss, so it needs no
reference model. In the locked TRL version the standalone ORPO trainer
was removed and the ORPO loss is selected through the DPO trainer with
loss_type="orpo", which is what this script does. Same preference
pairs, step count and starting adapter as train_dpo.py, so the three
preference methods share one protocol.
Usage: python train_orpo.py [--steps N]
Output: ch07/orpo_adapter/ with train_meta.json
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
    ap.add_argument("--out", default=str(Path(__file__).parent / "orpo_adapter"))
    args = ap.parse_args()
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    rows = load_jsonl(Path(__file__).parent / "preferences.jsonl")
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows])
    tok = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)
    cfg = DPOConfig(output_dir=args.out, per_device_train_batch_size=2, gradient_accumulation_steps=4,
                    max_steps=args.max_steps, learning_rate=5e-5, beta=0.1, logging_steps=5,
                    save_strategy="no", bf16=True, max_length=512, report_to=[], seed=20261206,
                    loss_type="orpo")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    t0 = time.time()
    result = trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    meta = {"base": args.base, "sft_adapter": args.sft_adapter, "pairs": len(ds),
            "max_steps": args.max_steps, "train_loss": result.training_loss,
            "train_runtime_s": round(time.time() - t0, 1),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    Path(args.out, "train_meta.json").write_text(json.dumps(meta, indent=2))
    print("TRAIN_META", json.dumps(meta))


if __name__ == "__main__":
    main()
