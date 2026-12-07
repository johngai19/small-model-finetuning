# 第 18 章配套代码 客服工单双任务模型

- `build_tickets.py` 工单语料构造，固定种子，产出分类与回复两任务的训练、验证、评估集及混合训练集。
- `evaluate_tickets.py` 双任务评估。分类统计类别、优先级与联合准确率，回复统计可解析率、字符级 F1 与关键槽位召回率。
- `flywheel_round.py` 一轮数据飞轮。模拟生产回流，执行接受过滤、去重与手机号脱敏，产出下一轮训练文件与治理报告。
- `regression_gate.py` 回归门禁。硬性规则与软性规则分列，输出 PASS、WAIVER_REQUIRED 或 BLOCK。
- `run_all.py` 生命周期总控，串行执行构造、训练、评估、飞轮、再训练与门禁。
- `edge_infer.py` 端侧推理。环境变量 EDGE_GGUF、EDGE_THREADS、EDGE_LIMIT、EDGE_OUT、EDGE_GGUF_SHA256 配置，加载前校验哈希，输出吞吐与峰值内存。

运行（在 code/ 目录下，使用锁定版本环境）：
python ch18/run_all.py
EDGE_GGUF=/path/to/model-q4_k_m.gguf EDGE_THREADS=4 python ch18/edge_infer.py --task classify
