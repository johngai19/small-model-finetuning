"""Chapter 11 - convert a finetuned HF model to GGUF and quantise.

Uses llama.cpp's convert_hf_to_gguf.py (clone llama.cpp once, see README)
and the llama-quantize binary built from the same tree.
  python convert_gguf.py --model ../ch05/lora_small_merged --outdir gguf_out
Produces <name>-f16.gguf, <name>-q8_0.gguf, <name>-q4_k_m.gguf and prints sizes.
Environment: LLAMA_CPP_DIR (default ./llama.cpp next to this file's parent).
"""
import argparse, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", default=str(HERE / "gguf_out"))
    ap.add_argument("--name", default="finetuned-small")
    args = ap.parse_args()
    llama = Path(os.environ.get("LLAMA_CPP_DIR", HERE / "llama.cpp"))
    if not (llama / "convert_hf_to_gguf.py").exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama)])
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    f16 = outdir / f"{args.name}-f16.gguf"
    run([sys.executable, str(llama / "convert_hf_to_gguf.py"), args.model,
         "--outfile", str(f16), "--outtype", "f16"])
    quant = llama / "build" / "bin" / "llama-quantize"
    if not quant.exists():
        run(["cmake", "-B", str(llama / "build"), "-S", str(llama), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"])
        run(["cmake", "--build", str(llama / "build"), "--target", "llama-quantize", "llama-cli", "-j", "8"])
    sizes = {f16.name: f16.stat().st_size}
    for tier in ("Q8_0", "Q4_K_M"):
        out = outdir / f"{args.name}-{tier.lower()}.gguf"
        run([str(quant), str(f16), str(out), tier])
        sizes[out.name] = out.stat().st_size
    for k, v in sizes.items():
        print(f"{k}: {v / 2**20:.1f} MiB")

if __name__ == "__main__":
    main()
