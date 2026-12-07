"""Chapter 18 - ticket model lifecycle pipeline.

One supervised process covering the case in the chapter: corpus build,
multi-task LoRA training, evaluation of the first model, one flywheel
round over simulated production traffic, candidate retraining on the
combined data, candidate evaluation and the regression gate. The gate
verdict is the process exit code (0 PASS or WAIVER handled by caller,
1 BLOCK). Configuration comes from environment variables
(FT_EPOCHS, FT_LIMIT_EVAL, FT_WORK_DIR). Logs are JSON lines.
Usage: python run_all.py
"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
PY = sys.executable


def log(event, **kw):
    print(json.dumps({"ts": round(time.time(), 1), "event": event, **kw}, ensure_ascii=False), flush=True)


def step(name, cmd):
    log("step_start", step=name, cmd=" ".join(map(str, cmd)))
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode != 0:
        log("step_failed", step=name, rc=r.returncode)
        sys.exit(r.returncode)
    log("step_ok", step=name, seconds=round(time.time() - t0, 1))


def main():
    epochs = os.environ.get("FT_EPOCHS", "2")
    work = Path(os.environ.get("FT_WORK_DIR", str(HERE / "lifecycle")))
    work.mkdir(parents=True, exist_ok=True)
    step("build_data", [PY, HERE / "build_tickets.py"])
    step("train_v1", [PY, CODE / "ch05" / "train_lora.py", "--data", HERE / "data" / "mixed_train.jsonl",
                      "--epochs", epochs, "--out", work / "lora_v1"])
    step("eval_v1", [PY, HERE / "evaluate_tickets.py", "--adapter", work / "lora_v1",
                     "--out", work / "metrics_v1.json"])
    step("flywheel", [PY, HERE / "flywheel_round.py"])
    combined = work / "combined_train.jsonl"
    with open(combined, "w", encoding="utf-8") as f:
        for src in (HERE / "data" / "mixed_train.jsonl", HERE / "data" / "next_round_train.jsonl"):
            f.write(Path(src).read_text(encoding="utf-8"))
    step("train_v2", [PY, CODE / "ch05" / "train_lora.py", "--data", combined,
                      "--epochs", epochs, "--out", work / "lora_v2"])
    step("eval_v2", [PY, HERE / "evaluate_tickets.py", "--adapter", work / "lora_v2",
                     "--out", work / "metrics_v2.json"])
    gate = subprocess.run([PY, HERE / "regression_gate.py", "--base", work / "metrics_v1.json",
                           "--cand", work / "metrics_v2.json", "--out", work / "gate_report.json"])
    log("gate_done", rc=gate.returncode)
    report = json.loads((work / "gate_report.json").read_text(encoding="utf-8"))
    sys.exit(0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
