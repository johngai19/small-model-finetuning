"""Shared helpers for the finetuning book code.

Reader-facing configuration uses environment variables only:
  SMALL_MODEL   default LiquidAI/LFM3-1.7B
  LARGE_MODEL   default Qwen/Qwen3.5-9B
  OPENROUTER_API_KEY / OPENROUTER_MODEL for the cloud comparison tier
  DATA_DIR      default ch02/data (produced by ch02/build_data.py)
"""
import json, os, re, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SMALL_MODEL = os.environ.get("SMALL_MODEL", "LiquidAI/LFM3-1.7B")
LARGE_MODEL = os.environ.get("LARGE_MODEL", "Qwen/Qwen3.5-9B")
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "ch02" / "data"))

EXTRACT_SYSTEM = (
    "你是一个信息抽取程序。你的唯一任务是把用户给出的文档内容抽取成 JSON 数据。\n"
    "规则：1. 只输出 JSON，不要输出任何解释文字。2. 只抽取原文中出现的信息，原文没有的字段填 null，禁止编造。"
    "3. 数值只写数字，单位单独填入 unit 字段。4. 字段名必须与要求完全一致，禁止自创字段。"
)
TOOL_SYSTEM = (
    "你是一个工具调用程序。根据用户请求，只输出一个 JSON 对象，格式为 "
    '{"name": "工具名", "arguments": {...}}，不要输出任何解释文字。可用工具：'
    "get_maintenance_info(product, item)、get_torque(product, part)、"
    "get_fault_procedure(product, fault_code)、get_document(doc_id)。"
)

def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def parse_json_loose(text):
    """Strip code fences / surrounding prose, then parse the first JSON object."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.M)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(t[i:j + 1])
    except Exception:
        return None

def field_score(pred, gold):
    """Exact-match field accuracy over gold keys; returns (correct, total)."""
    if not isinstance(pred, dict):
        return 0, len(gold)
    c = 0
    for k, v in gold.items():
        pv = pred.get(k)
        if isinstance(v, dict):
            cc, _ = field_score(pv if isinstance(pv, dict) else {}, v)
            c += cc
        elif pv == v or (pv is not None and str(pv) == str(v)):
            c += 1
    total = sum(len(v) if isinstance(v, dict) else 1 for v in gold.values())
    return c, total

def score_rows(preds, golds):
    """preds/golds: list of dict targets. Returns aggregate metrics."""
    exact = 0; fc = ft = 0; parsed = 0
    for p, g in zip(preds, golds):
        if p is not None:
            parsed += 1
        c, t = field_score(p, g)
        fc += c; ft += t
        if p is not None and c == t:
            exact += 1
    n = max(len(golds), 1)
    return {"n": len(golds), "json_parse_rate": round(parsed / n, 4),
            "exact_match": round(exact / n, 4), "field_accuracy": round(fc / max(ft, 1), 4)}
