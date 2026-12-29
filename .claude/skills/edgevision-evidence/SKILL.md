---
name: edgevision-evidence
description: 冻结实验口径、复算指标、核对哈希、归档失败与脱敏证据。
---

# 实验与复算

以下路径和命令相对 `projects/edgevision/`。

- 先确定业务失败、输入、分母、计时端点和验收预算。按 `docs/aerial-experiment.md` 保留原版 U、等价适配 E、单项变体 V、回退 R。
- 同源逐条配对，报告缺失、拒答、失败、收益和退化。主机夹具、板侧回放、真实相机、性能及长稳分列。旧 M 系列单独记账。
- 每轮用新 run_id。保留退出码、stderr、参数、运行库和实际源码摘要。板端可能只同步了部分文件，不能仅凭 HEAD 认定运行版本。
- 只按问题 ID 检索 `docs/debugging_journal.md`。故障正文集中在该处，记录环境、触发、预期、复现、证据、假设、修复、复测和遗留项。重试通过不代表根因已修复。
- 精选证据放 `evidence/`，剔除凭据、私有路径、权重、引擎、个人影像和完整 bag。大文本可压缩，保留可独立复算的清单。
- 例如 `python3 -B evidence/2026-12-27/flow/verify.py` 可离线核对 J13 配对统计、调度与 MCAP 绑定。原始输入、汇总与脚本版本需对应。
- 核对本地、目标端与待发布 Git blob 的 SHA-256，注意换行和 `-text`。涉及验收、交接或贡献时分别更新 `docs/progress.md`、`docs/learning_checkpoint.md`、`../../UPSTREAM.md`，引用证据即可。

[Jetson 回归清单](../../../projects/edgevision/docs/home-2026-12-30.md)用 `-DEDGEVISION_ENABLE_EVIDENCE_TESTS=ON` 注册 18 个 CTest 离线检查。按 `ctest -L evidence` 单独运行，分文件 Python 测试与 CTest 有重叠，跳过和未测均单列。
