"""Chapter 5 - LoRA / QLoRA training (works for both model sizes).

  python train_lora.py --model LiquidAI/LFM3-1.7B --out lora_small
  python train_lora.py --model Qwen/Qwen3.5-9B --qlora --out qlora_large
  python train_lora.py ... --merge   # also export a merged standalone model
The adapter is always saved; with --merge a merged copy is written to
<out>_merged for deployment paths that cannot load adapters.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, SMALL_MODEL, load_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=SMALL_MODEL)
    ap.add_argument("--data", default=str(DATA_DIR / "mixed_train.jsonl"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).parent / "lora_small"))
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = load_jsonl(args.data)
    if args.limit:
        rows = rows[:args.limit]
    ds = Dataset.from_list([{"messages": r["messages"]} for r in rows])
    tok = AutoTokenizer.from_pretrained(args.model)
    model_kwargs = {"dtype": torch.bfloat16}
    if args.qlora:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    # Qwen3.5-9B is multimodal (image-text-to-text); its text decoder is used for SFT.
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, use_kernels=False, **model_kwargs)
    except Exception as e:
        print("AutoModelForCausalLM failed, falling back to AutoModelForImageTextToText:", e)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.model, use_kernels=False, **model_kwargs)
    print(f"train rows={len(ds)} model={args.model} qlora={args.qlora}")
    lora = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.0, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = SFTConfig(output_dir=args.out, num_train_epochs=args.epochs, per_device_train_batch_size=args.bs,
                    gradient_accumulation_steps=args.accum, learning_rate=args.lr, lr_scheduler_type="cosine",
                    warmup_steps=3, logging_steps=5, save_strategy="no", bf16=True,
                    activation_checkpointing=True, max_length=args.maxlen, packing=False,
                    assistant_only_loss=True, report_to=[], seed=20261206)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora, processing_class=tok)
    t0 = time.time()
    result = trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    peak = torch.cuda.max_memory_allocated() / 2**30
    meta = {"model": args.model, "qlora": args.qlora, "rank": args.rank, "rows": len(ds),
            "epochs": args.epochs, "train_loss": result.training_loss,
            "train_runtime_s": round(time.time() - t0, 1), "peak_gpu_mem_gb": round(peak, 2)}
    Path(args.out, "train_meta.json").write_text(json.dumps(meta, indent=2))
    print("TRAIN_META", json.dumps(meta))
    if args.merge:
        merged_dir = args.out + "_merged"
        print("merging adapter ->", merged_dir)
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False)
        from peft import PeftModel
        merged = PeftModel.from_pretrained(base, args.out).merge_and_unload()
        merged.save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        print("MERGED_OK", merged_dir)

if __name__ == "__main__":
    main()
