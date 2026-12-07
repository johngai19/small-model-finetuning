"""Chapter 11 - GPTQ post-training quantization of the merged model.

Runs in a separate tool environment (gptqmodel installed outside the
book's locked training stack) because GPTQ needs its own quantizer.
Calibrates on training prompts, quantizes to 4 bit group 128, saves
the quantized model, then evaluates it on both eval sets with the
book's scoring functions.
Usage: PYTHONPATH=<gptq_lib> python quantize_gptq.py --model ../ch05/lora_small_merged
Output: ch11/gptq_out/ + ch11/gptq_eval.json
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from shared_lib import DATA_DIR, load_jsonl, parse_json_loose, score_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(CODE / "ch05" / "lora_small_merged"))
    ap.add_argument("--out", default=str(HERE / "gptq_out"))
    ap.add_argument("--calib", type=int, default=64)
    args = ap.parse_args()

    from gptqmodel import GPTQModel, QuantizeConfig

    rows = load_jsonl(DATA_DIR / "mixed_train.jsonl")[:args.calib]
    calib = []
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    for r in rows:
        text = tok.apply_chat_template(r["messages"], tokenize=False)
        calib.append(text)
    qcfg = QuantizeConfig(bits=4, group_size=128)
    model = GPTQModel.load(args.model, qcfg)
    model.quantize(calib)
    model.save(args.out)
    tok.save_pretrained(args.out)

    # reload and evaluate
    model2 = GPTQModel.load(args.out)
    result = {}
    for task in ("extract", "tool"):
        erows = load_jsonl(DATA_DIR / f"{task}_eval.jsonl")
        preds = []
        for r in erows:
            text = tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
            out = model2.generate(text, max_new_tokens=160, do_sample=False)
            s = out if isinstance(out, str) else str(out)
            preds.append(parse_json_loose(s))
        result[task] = score_rows(preds, [r["target"] for r in erows])
        print(task, json.dumps(result[task]))
    result["size_bytes"] = sum(f.stat().st_size for f in Path(args.out).rglob("*") if f.is_file())
    (HERE / "gptq_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GPTQ_DONE", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
