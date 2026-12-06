"""Chapter 7 - build DPO preference pairs from scored samples.

For each training prompt we need a chosen (gold-format, correct) and a
rejected (plausible but wrong) completion. The rejected samples are
constructed by controlled corruption of the gold target - a wrong value, a
renamed field, or prose wrapped around the JSON - which mirrors the three
failure families the evaluation in ch08 actually observes.
Output: ch07/preferences.jsonl in TRL DPO format {prompt, chosen, rejected}
(prompt/chosen/rejected are message lists).
"""
import copy, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import DATA_DIR, load_jsonl, write_jsonl

def corrupt(tgt, rng):
    t = copy.deepcopy(tgt)
    mode = rng.choice(["value", "field", "prose"])
    if mode == "value":
        for k, v in t.items():
            if isinstance(v, (int, float)):
                t[k] = v + rng.choice([100, 500, -50]); break
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, str):
                        v[kk] = vv + "X"; break
                break
        else:
            k = next(iter(t)); t[k] = str(t[k]) + "（修订）"
        return json.dumps(t, ensure_ascii=False), mode
    if mode == "field":
        k = next(iter(t)); t[k + "_name" if not k.endswith("e") else k + "x"] = t.pop(k)
        return json.dumps(t, ensure_ascii=False), mode
    return "抽取结果如下：" + json.dumps(t, ensure_ascii=False), mode

def main():
    rng = random.Random(20261206)
    rows = load_jsonl(DATA_DIR / "mixed_train.jsonl")[:80]
    out = []
    for r in rows:
        rejected, mode = corrupt(r["target"], rng)
        out.append({"prompt": r["messages"][:2],
                    "chosen": [{"role": "assistant", "content": r["messages"][2]["content"]}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                    "corruption": mode})
    write_jsonl(Path(__file__).parent / "preferences.jsonl", out)
    print(f"preference pairs: {len(out)}")

if __name__ == "__main__":
    main()
