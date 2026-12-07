"""Chapter 12 - constrained decoding comparison on CPU (llama.cpp).

Runs the Q4_K_M GGUF twice over the same eval prompts: once free-form,
once with a JSON grammar derived from the extraction schema. Records
parse / exact / field for both modes, so the chapter can separate what
fine-tuning guarantees from what decoding constraints guarantee.
Usage: python constrained_bench.py --gguf <file> [--limit 20]
Output: ch12/constrained_bench.json
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from shared_lib import DATA_DIR, load_jsonl, parse_json_loose, score_rows  # noqa: E402

GRAMMAR = r'''
root ::= object
object ::= "{" ws (pair ("," ws pair)*)? ws "}"
pair ::= string ws ":" ws value
value ::= string | number | object | array
array ::= "[" ws (value ("," ws value)*)? ws "]"
string ::= "\"" ([^"\\] | "\\" .)* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
ws ::= [ \t\n]*
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    from llama_cpp import Llama, LlamaGrammar

    rows = load_jsonl(DATA_DIR / "extract_eval.jsonl")[:args.limit]
    llm = Llama(model_path=args.gguf, n_ctx=1024, n_threads=4, verbose=False)
    grammar = LlamaGrammar.from_string(GRAMMAR)
    result = {}
    for mode, kw in (("free", {}), ("grammar", {"grammar": grammar})):
        preds = []
        for r in rows:
            out = llm.create_chat_completion(messages=r["messages"][:2], max_tokens=160, temperature=0, **kw)
            preds.append(parse_json_loose(out["choices"][0]["message"]["content"]))
        result[mode] = score_rows(preds, [r["target"] for r in rows])
        print(mode, json.dumps(result[mode]))
    (HERE / "constrained_bench.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
