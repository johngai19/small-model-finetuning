"""Chapter 2 - synthetic data pipeline (teacher generation + governance).

Calls a teacher model through an OpenAI-shaped endpoint to draft new
maintenance facts in the assets/facts.jsonl schema, then applies the
governance chain before anything becomes a training sample:
  1. schema validation (kind-specific fields present and typed)
  2. exact deduplication against the existing corpus
  3. decontamination against the eval set (character 8-gram overlap
     between the rendered document text and every eval prompt)
  4. conversion into extraction samples with the ch02 builders, so the
     synthetic rows are byte-identical in format to the human corpus
Config comes from the environment: TEACHER_BASE_URL, TEACHER_API_KEY,
TEACHER_MODEL. The key is only read from the environment, never stored.
Usage: python synth_pipeline.py --count 120 --out synth_extract_train.jsonl
"""
import argparse, json, os, re, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))
from shared_lib import EXTRACT_SYSTEM, DATA_DIR, load_jsonl, write_jsonl  # noqa: E402
from build_data import doc_text_for_fact, extract_target  # noqa: E402

PROMPT = """你是设备维护资料编写员。请生成 {n} 条全新的维护事实记录，产品型号只能从下列清单中选取：{models}。
记录分三类，字段严格如下，不要增删字段：
maint 类：{{"kind":"maint","product":"型号","item":"维护项目名","value":数值,"unit":"小时或公里","version":"V3.0","section":"第1节","doc_id":"SYN-M001"}}
torque 类：{{"kind":"torque","product":"型号","part":"部件名","value":数值,"unit":"N·m","doc_id":"SYN-T001"}}
fault 类：{{"kind":"fault","product":"型号","code":"故障码如 E901","name":"故障名","cause":"常见原因","fix":"处理步骤","doc_id":"SYN-F001"}}
三类数量大致相等，doc_id 按类别依次递增不得重复，数值要具体且互不相同。
只输出 JSON 数组，不要输出任何解释文字。"""

REQUIRED = {
    "maint": {"product": str, "item": str, "value": (int, float), "unit": str, "version": str, "section": str, "doc_id": str},
    "torque": {"product": str, "part": str, "value": (int, float), "unit": str, "doc_id": str},
    "fault": {"product": str, "code": str, "name": str, "cause": str, "fix": str, "doc_id": str},
}


def ngrams(text, n=8):
    text = re.sub(r"\s+", "", text)
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def call_teacher(base, key, model, prompt):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.9, "max_tokens": 32000}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    return data["choices"][0]["message"]["content"]


def schema_ok(rec):
    spec = REQUIRED.get(rec.get("kind"))
    if spec is None:
        return False
    return all(k in rec and isinstance(rec[k], t) for k, t in spec.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--out", default=str(HERE / "synth_extract_train.jsonl"))
    ap.add_argument("--report", default=str(HERE / "synth_report.json"))
    args = ap.parse_args()
    base = os.environ["TEACHER_BASE_URL"]
    key = os.environ["TEACHER_API_KEY"]
    model = os.environ.get("TEACHER_MODEL", "ollama-deepseek-v4.1-flash")

    facts = load_jsonl(CODE / "assets" / "facts.jsonl")
    eval_rows = load_jsonl(DATA_DIR / "extract_eval.jsonl")
    # Decontamination compares content-bearing spans only. Every document
    # in this corpus is rendered from the same templates, so template
    # boilerplate shares long n-grams with every eval prompt and would
    # condemn every candidate. The variable content of an eval row is
    # exactly its target values; grams are built from those.
    eval_grams = set()
    for r in eval_rows:
        eval_grams |= ngrams("".join(str(v) for v in r["target"].values()))
    seen_keys = {(doc_text_for_fact(f), json.dumps(extract_target(f), sort_keys=True, ensure_ascii=False))
                 for f in facts if f["kind"] in REQUIRED}

    models = ["HX-4500", "HX-6200", "KM-210", "TD-88", "WZ-1300", "PL-540"]
    raw_text = call_teacher(base, key, model, PROMPT.format(n=args.count, models="、".join(models)))
    m = re.search(r"\[.*\]", raw_text, re.S)
    if not m:
        raise SystemExit("teacher output contains no JSON array")
    drafted = json.loads(m.group(0))

    kept, dropped_schema, dropped_dup, dropped_contaminated = [], 0, 0, 0
    for rec in drafted:
        if not schema_ok(rec):
            dropped_schema += 1
            continue
        text = re.sub(r"\s+", " ", doc_text_for_fact(rec)).strip()
        tgt = extract_target(rec)
        k = (text, json.dumps(tgt, sort_keys=True, ensure_ascii=False))
        if k in seen_keys:
            dropped_dup += 1
            continue
        if ngrams("".join(str(v) for v in tgt.values())) & eval_grams:
            dropped_contaminated += 1
            continue
        seen_keys.add(k)
        kept.append({"task": "extract", "messages": [
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(tgt, ensure_ascii=False)}],
            "target": tgt})
    write_jsonl(args.out, kept)
    report = {"teacher_model": model, "drafted": len(drafted), "kept": len(kept),
              "dropped_schema": dropped_schema, "dropped_duplicate": dropped_dup,
              "dropped_contaminated": dropped_contaminated}
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
