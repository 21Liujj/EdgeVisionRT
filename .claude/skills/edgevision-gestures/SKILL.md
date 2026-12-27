---
name: edgevision-gestures
description: J05 手势事件、驻留和取消规则或因果 TCN 对照。
---

# J05 连续手势与动作时序

- 在 `projects/edgevision/` 读 `tools/j05_interaction.py` 的 `synthetic`、`replay` 与 `train`。状态机和因果模型分别在 `perception/edgevision_perception/interaction.py` 与同目录 `tcn.py`。
- 用帧时间 `t_s` 计算接近、驻留、确认、取消和冷却。回放擦过、停顿、抖动、掉帧、长遮挡、重复帧、冲突与换代。同一有效动作只报一次。
- 运行 `python3 -B tests/test_j05_interaction.py`。因果性测试需要 PyTorch，检查修改未来帧后历史输出不变。记录跳过项。
- 用获准且带时序标注的人手序列，按人、场次、物体组合隔离训练和留出组。标明采样间隔与缺失关节，冻结阈值后同组比较 FSM 与 TCN。
- 分事件报告误触发、漏报、F1 和板端决策延迟。`train --smoke` 只检验合成训练流程，尚缺真实留出对照。
