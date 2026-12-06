"""Chapter 9 - catastrophic-forgetting regression check.

Two probes, run before (base) and after (finetuned) on the same inputs:
  1) perplexity on held-out general Chinese/English prose (not from the task corpus)
  2) a small general-knowledge multiple-choice set scored by log-likelihood
Usage: python forgetting.py --label base --model ... [--adapter ...]
       python forgetting.py --compare results/base.json results/ft.json
Output: ch09/results/<label>.json
"""
import argparse, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import SMALL_MODEL

PROSE = [
    "城市的清晨从菜市场开始。摊主们把新鲜的蔬菜码放整齐，讨价还价的声音此起彼伏，"
    "这是属于普通人的一天里最有烟火气的时刻。",
    "The history of the railway began in the early nineteenth century, when steam "
    "locomotives first connected industrial towns and changed the pace of trade.",
    "学习一门外语最难的部分不是背单词，而是坚持每天使用它，哪怕只是读一页书或者听一段广播。",
    "Photosynthesis is the process by which green plants convert sunlight, water and "
    "carbon dioxide into oxygen and glucose, sustaining almost all life on Earth.",
    "会议决定将下一季度的预算优先用于设备维护，因为过去一年里三次停机都与老化部件有关。",
]
MCQ = [
    ("中国的首都是哪里？", ["上海", "北京", "广州", "深圳"], 1),
    ("水的化学式是？", ["CO2", "O2", "H2O", "NaCl"], 2),
    ("Which planet is known as the Red Planet?", ["Venus", "Mars", "Jupiter", "Saturn"], 1),
    ("7 乘以 8 等于多少？", ["54", "56", "63", "48"], 1),
    ("光在真空中的速度约为每秒多少公里？", ["30万公里", "15万公里", "3万公里", "100万公里"], 0),
    ("《红楼梦》的作者是？", ["罗贯中", "施耐庵", "曹雪芹", "吴承恩"], 2),
    ("The capital of France is?", ["London", "Berlin", "Paris", "Madrid"], 2),
    ("一年有多少个月？", ["10", "11", "12", "13"], 2),
]

def run(model_id, adapter):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(adapter or model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    def nll(text):
        enc = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**enc, labels=enc["input_ids"])
        return out.loss.item(), enc["input_ids"].shape[1]
    total_loss, total_tok = 0.0, 0
    for p in PROSE:
        l, n = nll(p); total_loss += l * n; total_tok += n
    ppl = math.exp(total_loss / total_tok)
    correct = 0
    for q, opts, gold in MCQ:
        scores = []
        for o in opts:
            l, n = nll(f"问题：{q}\n答案：{o}")
            scores.append(-l * n)
        if scores.index(max(scores)) == gold:
            correct += 1
    return {"perplexity_general": round(ppl, 3), "mcq_accuracy": round(correct / len(MCQ), 4),
            "mcq_correct": correct, "mcq_n": len(MCQ)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label"); ap.add_argument("--model", default=SMALL_MODEL)
    ap.add_argument("--adapter"); ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        a = json.loads(Path(args.compare[0]).read_text()); b = json.loads(Path(args.compare[1]).read_text())
        print(json.dumps({"base": a, "finetuned": b,
                          "ppl_delta": round(b["perplexity_general"] - a["perplexity_general"], 3),
                          "mcq_delta": round(b["mcq_accuracy"] - a["mcq_accuracy"], 4)}, ensure_ascii=False, indent=2))
        return
    res = run(args.model, args.adapter)
    res["label"] = args.label; res["model"] = args.model; res["adapter"] = args.adapter
    out = Path(__file__).parent / "results" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False), "\nWROTE", out)

if __name__ == "__main__":
    main()
