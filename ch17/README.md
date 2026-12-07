# 第 17 章配套代码 维修问答模型生产交付

- `run_all.py` 交付流水线总控。环境变量 FT_EPOCHS、FT_LIMIT_TRAIN、FT_LIMIT_EVAL、FT_WORK_DIR 控制档位与产物目录，日志为 JSON 行，任一步骤失败即停并以该步骤退出码退出。
- `versioning.py` 数据与模型版本清单。输出各训练文件的行数、sha256 与目标字段集合、适配器配置与训练参数记录。
- `acceptance.py` 交付验收。阈值在训练前写定，硬性检查不通过时退出码为 1，可直接作发布流水线门禁。

运行（在 code/ 目录下，使用锁定版本环境）：
FT_EPOCHS=1 FT_LIMIT_TRAIN=96 python ch17/run_all.py
