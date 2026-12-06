# 小模型微调与本地部署 - 配套代码

主线任务：把两个小模型（`LiquidAI/LFM3-1.7B` 与 `Qwen/Qwen3.5-9B`）针对
结构化抽取与工具调用两类任务做微调，并部署到本地推理栈。每个结论都给出
微调前、微调后与云端大模型（经 OpenRouter 调用）的三方对照。

## 环境

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

云端对照需要环境变量（不要写入任何文件）：

```bash
export OPENROUTER_API_KEY=...        # 你的 OpenRouter 钥
export OPENROUTER_MODEL=...          # /models 列表中的 DeepSeek Flash 档模型名
```

可选覆盖：`SMALL_MODEL`、`LARGE_MODEL`、`DATA_DIR`。

## 章节与脚本

| 章 | 目录 | 入口 | 产物 |
|---|---|---|---|
| 2 | ch02 | `build_data.py` | data/*.jsonl、stats.json |
| 3 | ch03 | `tokenize_stats.py` | length_stats.json |
| 4 | ch04 | `train_full.py` | full_sft/（全参 SFT 检查点） |
| 5 | ch05 | `train_lora.py` | lora_small / qlora_large adapter，`--merge` 出合并模型 |
| 6 | ch06 | `compare_quant.py` | comparison.json（QLoRA 对 LoRA） |
| 7 | ch07 | `build_preferences.py`、`train_dpo.py` | preferences.jsonl、dpo_adapter |
| 8 | ch08 | `evaluate.py` | results/*.json（基线/全参/LoRA/云端四档） |
| 9 | ch09 | `forgetting.py` | results/*.json（困惑度与通用知识对照） |
| 10 | ch10 | `merge.py` | merged_adapter、merge_eval.json |
| 11 | ch11 | `convert_gguf.py`、`run_gguf.py` | gguf_out/*.gguf、gguf_eval_*.json |
| 12 | ch12 | `client.py`（vLLM 与 Ollama 两种后端） | serving_*.json |
| 13 | ch13 | `run_cpu.py` | cpu_results.json（纯 CPU 档位） |
| 14 | ch14 | `flywheel.py --make-demo` | next_round_train.jsonl、flywheel_report.json |
| 16 | ch16 | `run_all.py` | e2e/（端到端快速档全程） |

第 1、15 章无代码。

## 数据

`assets/facts.jsonl`（240 条设备维护事实）与 `assets/eval_questions.jsonl`
（120 条带金标的问题）是全书贯穿素材；ch02 从中派生两类任务的训练、
验证与评估集（固定种子 20261206，可复现）。

## 服务化（第 12 章）

```bash
# vLLM（在装有 vllm 的环境中）
vllm serve ch05/lora_small_merged --port 8000
python ch12/client.py --backend vllm --base-url http://localhost:8000/v1

# Ollama
ollama serve &  # 若服务未运行
cd ch12 && ollama create finetuned-small -f Modelfile
python client.py --backend ollama --base-url http://localhost:11434
```

运行日志留存在 `runs/`（文件名 `chNN-*.log`）。
