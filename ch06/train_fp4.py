"""Chapter 6 - QLoRA with FP4 quantization (extra tier next to NF4).

Same data, rank, epochs and eval protocol as compare_quant.py; only the
4-bit storage type changes (bnb_4bit_quant_type="fp4", double quant on).
Trains on the extraction set, then evaluates the adapter with the ch08
harness functions on the bf16 base, exactly like the NF4 tier.
Usage: python train_fp4.py [--epochs 2]
Output: ch06/qlora_fp4/ + ch06/fp4_result.json
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "ch08"))
from shared_lib import DATA_DIR, SMALL_MODEL, load_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--out", default=str(HERE / "qlora_fp4"))
    args = ap.parse_args()
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = load_jsonl(DATA_DIR / "extract_train.jsonl")
    ds = Dataset.from_list([{"messages": r["messages"]} for r in rows])
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, quantization_config=bnb,
                                                 device_map="cuda", use_kernels=False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = SFTConfig(output_dir=args.out, per_device_train_batch_size=2, gradient_accumulation_steps=4,
                    num_train_epochs=args.epochs, learning_rate=1e-4, logging_steps=10,
                    save_strategy="no", bf16=True, max_length=512, report_to=[], seed=20261206)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora, processing_class=tok)
    t0 = time.time()
    result = trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    meta = {"train_loss": result.training_loss, "train_runtime_s": round(time.time() - t0, 1),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "rows": len(rows)}
    Path(args.out, "train_meta.json").write_text(json.dumps(meta, indent=2))
    print("TRAIN_META", json.dumps(meta))

    from evaluate import gen_local  # ch08 harness
    from shared_lib import parse_json_loose, score_rows
    eval_rows = load_jsonl(DATA_DIR / "extract_eval.jsonl")
    outs = gen_local(SMALL_MODEL, args.out, eval_rows)
    m = score_rows([parse_json_loose(o) for o in outs], [r["target"] for r in eval_rows])
    res = {**meta, **m, "eval_n": len(eval_rows)}
    (HERE / "fp4_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FP4_RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
