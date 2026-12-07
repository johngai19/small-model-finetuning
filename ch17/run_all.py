"""Chapter 17 - production delivery pipeline for the maintenance model.

Runs the full delivery chain as one supervised process: data build,
LoRA training with merge, four-tier evaluation inputs, forgetting
probe, GGUF conversion and quantisation, dataset version manifest and
the acceptance check. Configuration comes from environment variables
(FT_EPOCHS, FT_LIMIT_TRAIN, FT_LIMIT_EVAL, FT_WORK_DIR); every step is
a subprocess whose failure stops the chain with the step name in the
structured log line. Logs are JSON lines on stdout.

  FT_EPOCHS=2 python run_all.py            # formal delivery run
  FT_EPOCHS=1 FT_LIMIT_TRAIN=96 python run_all.py   # smoke run

Exit code 0 means the chain completed and acceptance passed.
"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
PY = sys.executable


def log(event, **kw):
    print(json.dumps({"ts": round(time.time(), 1), "event": event, **kw}, ensure_ascii=False), flush=True)


def step(name, cmd, **kw):
    log("step_start", step=name, cmd=" ".join(map(str, cmd)))
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], **kw)
    if r.returncode != 0:
        log("step_failed", step=name, rc=r.returncode)
        sys.exit(r.returncode)
    log("step_ok", step=name, seconds=round(time.time() - t0, 1))


def main():
    epochs = os.environ.get("FT_EPOCHS", "2")
    limit_train = os.environ.get("FT_LIMIT_TRAIN", "0")
    limit_eval = os.environ.get("FT_LIMIT_EVAL", "0")
    work = Path(os.environ.get("FT_WORK_DIR", str(HERE / "delivery")))
    work.mkdir(parents=True, exist_ok=True)
    adapter = work / "lora"
    merged = work / "lora_merged"

    step("data", [PY, CODE / "ch02" / "build_data.py"])
    train_cmd = [PY, CODE / "ch05" / "train_lora.py", "--epochs", epochs,
                 "--limit", limit_train, "--merge", "--out", adapter]
    step("train", train_cmd)
    step("eval", [PY, CODE / "ch08" / "evaluate.py", "--label", "delivery",
                  "--model", merged, "--out", work / "eval_delivery.json"])
    step("forgetting", [PY, CODE / "ch09" / "forgetting.py", "--label", "delivery",
                        "--model", merged])
    step("gguf", [PY, CODE / "ch11" / "convert_gguf.py", "--model", merged,
                  "--outdir", work / "gguf_out"])
    step("versioning", [PY, HERE / "versioning.py", "--data-dir", CODE / "ch02" / "data",
                        "--adapter", adapter, "--out", work / "manifest.json"])
    gguf_eval = CODE / "ch11" / "gguf_eval_finetuned-small-q4_k_m.json"
    acc = subprocess.run([PY, HERE / "acceptance.py", "--eval", work / "eval_delivery.json",
                          "--forgetting", CODE / "ch09" / "results" / "delivery.json",
                          "--gguf", gguf_eval, "--out", work / "acceptance_report.json"])
    log("acceptance_done", rc=acc.returncode)
    sys.exit(acc.returncode)


if __name__ == "__main__":
    main()
