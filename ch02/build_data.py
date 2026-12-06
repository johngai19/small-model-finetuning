"""Chapter 2 - build training data for two tasks from the shared corpus.

Sources (assets/): facts.jsonl (240 structured facts about the HY equipment
corpus: maintenance / torque / fault) and eval_questions.jsonl (120 questions
with gold document ids and answers).

Outputs (ch02/data/):
  extract_train.jsonl / extract_valid.jsonl / extract_eval.jsonl
  tool_train.jsonl    / tool_valid.jsonl    / tool_eval.jsonl
  mixed_train.jsonl   / mixed_valid.jsonl   (both tasks, chat format)
  stats.json
Each row: {"task": ..., "messages": [system, user, assistant], "target": {...}}
Cleaning: whitespace normalisation, exact dedup on (user, target), JSON
validation of every target, deterministic split with a fixed seed.
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared_lib import EXTRACT_SYSTEM, TOOL_SYSTEM, load_jsonl, write_jsonl

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
OUT = HERE / "data"
SEED = 20261206

MAINT_ITEMS = ["润滑油更换", "油气分离滤芯更换", "空气滤芯清洁", "冷却液更换", "皮带张紧检查", "绝缘电阻复测"]

def doc_text_for_fact(f):
    """Render a short document passage for a fact, in the style of the source manuals."""
    if f["kind"] == "maint":
        return (f"衡岳重工技术服务部维护手册（版本 {f['version']}，{f['section']}）："
                f"{f['product']} 空压机的{f['item']}周期为每 {f['value']} {f['unit']} 一次。"
                f"作业完成后填写维护记录单，记录单号与文档编号 {f['doc_id']} 一并归档。")
    if f["kind"] == "torque":
        return (f"衡岳重工装配通知（文档编号 {f['doc_id']}）：{f['product']} 的{f['part']}"
                f"紧固扭矩应为 {f['value']} {f['unit']}。紧固时按对角顺序分两次完成。")
    return (f"衡岳重工故障处理规程（文档编号 {f['doc_id']}）：{f['product']} 报故障码 {f['code']}"
            f"（{f['name']}），常见原因为{f['cause']}。处理步骤为：{f['fix']}")

def extract_target(f):
    if f["kind"] == "maint":
        return {"product": f["product"], "item": f["item"], "value": f["value"],
                "unit": f["unit"], "doc_id": f["doc_id"]}
    if f["kind"] == "torque":
        return {"product": f["product"], "part": f["part"], "value": f["value"],
                "unit": f["unit"], "doc_id": f["doc_id"]}
    return {"product": f["product"], "fault_code": f["code"], "action": f["fix"],
            "doc_id": f["doc_id"]}

FAULT_CODES = {}

def main():
    facts = load_jsonl(ASSETS / "facts.jsonl")
    questions = load_jsonl(ASSETS / "eval_questions.jsonl")
    # fault facts in facts.jsonl use kind=fault with code/action if present; the
    # corpus also encodes fault handling in eval answers - build fault rows
    # from the question set where type=fault.
    by_doc = {}
    extract_rows = []
    seen = set()
    for f in facts:
        if f["kind"] not in ("maint", "torque", "fault"):
            continue
        text = re.sub(r"\s+", " ", doc_text_for_fact(f)).strip()
        tgt = extract_target(f)
        key = (text, json.dumps(tgt, sort_keys=True, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        extract_rows.append({"task": "extract", "messages": [
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(tgt, ensure_ascii=False)}],
            "target": tgt})
    # fault extraction rows from questions (answer = action text)
    fault_seen = set()
    for q in questions:
        if q["type"] != "fault":
            continue
        m = re.match(r"(HY-[A-Z]\d+) 报故障码 ([A-Z]+\d+)（(.+?)）", q["q"])
        if not m:
            continue
        product, code, name = m.groups()
        text = (f"衡岳重工故障处理规程（文档编号 {q['gold'][0]}）：{product} 报故障码 {code}"
                f"（{name}）时，处理步骤为：{q['answer']}")
        tgt = {"product": product, "fault_code": code, "action": q["answer"], "doc_id": q["gold"][0]}
        key = (text, json.dumps(tgt, sort_keys=True, ensure_ascii=False))
        if key in fault_seen or key in seen:
            continue
        fault_seen.add(key)
        extract_rows.append({"task": "extract", "messages": [
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(tgt, ensure_ascii=False)}],
            "target": tgt})
        FAULT_CODES[(product, code)] = tgt

    # ---- tool calling rows ----
    tool_rows = []
    tseen = set()
    def add_tool(user, tgt):
        key = (user, json.dumps(tgt, sort_keys=True, ensure_ascii=False))
        if key in tseen:
            return
        tseen.add(key)
        tool_rows.append({"task": "tool", "messages": [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(tgt, ensure_ascii=False)}],
            "target": tgt})
    for f in facts:
        if f["kind"] == "maint":
            add_tool(f"查一下 {f['product']} 的{f['item']}周期",
                     {"name": "get_maintenance_info", "arguments": {"product": f["product"], "item": f["item"]}})
        elif f["kind"] == "torque":
            add_tool(f"{f['product']} 的{f['part']}紧固扭矩是多少？",
                     {"name": "get_torque", "arguments": {"product": f["product"], "part": f["part"]}})
        elif f["kind"] == "fault":
            add_tool(f"{f['product']} 报故障码 {f['code']}（{f['name']}）应如何处理？",
                     {"name": "get_fault_procedure", "arguments": {"product": f["product"], "fault_code": f["code"]}})
    for q in questions:
        if q["type"] == "fault":
            m = re.match(r"(HY-[A-Z]\d+) 报故障码 ([A-Z]+\d+)", q["q"])
            if m:
                add_tool(q["q"], {"name": "get_fault_procedure",
                                  "arguments": {"product": m.group(1), "fault_code": m.group(2)}})
        else:
            add_tool(f"打开文档 {q['gold'][0]} 给我看", {"name": "get_document", "arguments": {"doc_id": q["gold"][0]}})

    rng = random.Random(SEED)
    def split(rows):
        rows = rows[:]
        rng.shuffle(rows)
        n = len(rows)
        n_eval = min(40, n // 5)
        n_valid = min(24, n // 8)
        return rows[n_eval + n_valid:], rows[n_eval:n_eval + n_valid], rows[:n_eval]

    etr, eva, eev = split(extract_rows)
    ttr, tva, tev = split(tool_rows)
    # validate every target parses back to the assistant content
    for rows in (etr, eva, eev, ttr, tva, tev):
        for r in rows:
            assert json.loads(r["messages"][2]["content"]) == r["target"]
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "extract_train.jsonl", etr); write_jsonl(OUT / "extract_valid.jsonl", eva); write_jsonl(OUT / "extract_eval.jsonl", eev)
    write_jsonl(OUT / "tool_train.jsonl", ttr); write_jsonl(OUT / "tool_valid.jsonl", tva); write_jsonl(OUT / "tool_eval.jsonl", tev)
    mixed_train = etr + ttr; rng.shuffle(mixed_train)
    mixed_valid = eva + tva; rng.shuffle(mixed_valid)
    write_jsonl(OUT / "mixed_train.jsonl", mixed_train); write_jsonl(OUT / "mixed_valid.jsonl", mixed_valid)
    stats = {"seed": SEED,
             "extract": {"train": len(etr), "valid": len(eva), "eval": len(eev)},
             "tool": {"train": len(ttr), "valid": len(tva), "eval": len(tev)},
             "mixed_train": len(mixed_train), "mixed_valid": len(mixed_valid),
             "extract_target_kinds": dict(Counter(str(sorted(r["target"].keys())) for r in etr + eva + eev)),
             "tool_names": dict(Counter(r["target"]["name"] for r in ttr + tva + tev))}
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
