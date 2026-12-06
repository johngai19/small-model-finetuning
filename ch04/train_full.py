"""Chapter 4 - full-parameter finetuning of the small model.

Trains SMALL_MODEL on ch02 mixed_train (extraction + tool calling) with all
parameters trainable. Tokenisation reuses the ch03 recipe: chat template,
prompt tokens masked to -100, completion-only loss.

The training loop is written out by hand on purpose. On the locked stack
(transformers 5.26 / trl 1.19 / accelerate 1.16) both the TRL SFTTrainer
and the plain Trainer OOM at 11.1 GB for this model on a 12 GB card, while
the identical manual step (measured in the probe runs kept in runs/)
peaks at 9.96 GB including the optimiser step - the framework wrappers
retain roughly 1.1 GB more during backward. Writing the loop out also
makes every memory term visible, which is the subject of this chapter.

Memory budget (RTX 3060 12 GB, measured): bf16 weights 3.22 GB, bf16
gradients ~3.4 GB, activations for the longest sequences ~3 GB. The
8-bit AdamW variant was measured OOM at 10.3 GB allocated (a 500 MiB
request on the second step); Adafactor's factored state is a few MB and
the full run completes at a 7.98 GB peak - at the cost of much weaker
updates at the same learning rate, which the ch08 evaluation makes
visible. Plain fp32 AdamW states alone would add 13.8 GB.

Usage: python train_full.py [--epochs 2] [--limit N] [--out DIR]
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, SMALL_MODEL, load_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=SMALL_MODEL)
    ap.add_argument("--data", default=str(DATA_DIR / "mixed_train.jsonl"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--optim", default="adafactor",
                    help="adafactor (default; the configuration that completes in 12 GB) "
                         "or adamw_bnb_8bit (measured OOM at 10.3 GB allocated, see FACTS)")
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--maxlen", type=int, default=288,
                    help="ch03 stats: full sequences max at 260 tokens")
    ap.add_argument("--out", default=str(Path(__file__).parent / "full_sft"))
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    rows = load_jsonl(args.data)
    if args.limit:
        rows = rows[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)

    def tokenize(r):
        full = tok.apply_chat_template(r["messages"], tokenize=True)
        prompt = tok.apply_chat_template(r["messages"][:2], tokenize=True, add_generation_prompt=True)
        full = full["input_ids"] if hasattr(full, "keys") else full
        prompt = prompt["input_ids"] if hasattr(prompt, "keys") else prompt
        ids = full[:args.maxlen]
        labels = ([-100] * len(prompt) + ids[len(prompt):])[:args.maxlen]
        return ids, labels

    encoded = [tokenize(r) for r in rows]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def make_batch(chunk):
        maxlen = max(len(x[0]) for x in chunk)
        ids = torch.tensor([x[0] + [pad] * (maxlen - len(x[0])) for x in chunk], device="cuda")
        labs = torch.tensor([x[1] + [-100] * (maxlen - len(x[1])) for x in chunk], device="cuda")
        attn = torch.tensor([[1] * len(x[0]) + [0] * (maxlen - len(x[0])) for x in chunk], device="cuda")
        return ids, labs, attn

    print(f"train rows={len(encoded)} model={args.model} device={torch.cuda.get_device_name(0)}")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False).cuda()
    # Gradient checkpointing was measured on this architecture at these
    # sequence lengths and gave no memory benefit (7.48 GB peak with and
    # without for a single step), so it is left off.
    model.config.use_cache = False
    model.train()
    if args.optim == "adamw_bnb_8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr)
    elif args.optim == "adafactor":
        # Factored second moment: a few MB of state instead of ~1.7 GB.
        # On this stack the 8-bit AdamW run OOMs on the second optimiser
        # step (a 500 MiB allocation at 10.3 GB already allocated);
        # Adafactor's small state leaves the headroom that step needs.
        opt = torch.optim.Adafactor(model.parameters(), lr=args.lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(encoded) / (args.bs * args.accum))
    total_steps = int(steps_per_epoch * args.epochs)
    sched = get_cosine_schedule_with_warmup(opt, 3, total_steps)
    rng = random.Random(20261206)
    t0 = time.time()
    step = 0; loss_acc = 0.0; micro = 0; step_losses = []
    done = False
    for epoch in range(math.ceil(args.epochs)):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for i in range(0, len(order), args.bs):
            chunk = [encoded[j] for j in order[i:i + args.bs]]
            ids, labs, attn = make_batch(chunk)
            out = model(input_ids=ids, labels=labs, attention_mask=attn)
            (out.loss / args.accum).backward()
            loss_acc += out.loss.item() / args.accum
            micro += 1
            if micro % args.accum == 0 or i + args.bs >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1; step_losses.append(loss_acc)
                if step % 5 == 0 or step == 1:
                    print(f"step {step}/{total_steps} loss {loss_acc:.4f} "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)
                loss_acc = 0.0
                if step >= total_steps:
                    done = True; break
        if done:
            break
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    peak = torch.cuda.max_memory_allocated() / 2**30
    meta = {"model": args.model, "rows": len(encoded), "epochs": args.epochs, "optim": args.optim,
            "train_loss": round(sum(step_losses) / max(len(step_losses), 1), 4), "optimizer_steps": step,
            "train_runtime_s": round(time.time() - t0, 1), "peak_gpu_mem_gb": round(peak, 2)}
    Path(args.out, "train_meta.json").write_text(json.dumps(meta, indent=2))
    print("TRAIN_META", json.dumps(meta))

if __name__ == "__main__":
    main()
