---
name: edgevision-timing
description: J01 / J06 / J09 时间戳、分位数、帧龄与外部时序。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J01 / J06 / J09 时间戳、分位数、帧龄与外部时序

[阶段入口](../../../projects/edgevision/docs/aerial-metrics.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

先画出 DQ、提交、GPU 完成、后处理、发布与接收各时间点。核实来源、单位、时钟、窗口和实际完成语义。跨设备先对时并报告误差。独立统计用 session / generation / frame_id 关联，sequence 另查缺口。

按原始分母核对未提交、在途、失败、成功与过期。空检测也算完成。全窗和预注册稳态分别算最近秩 P50/P95/P99、最长空窗（含首尾）、吞吐和样本数，负数、重复、空窗、回绕和换代均有夹具。

M6 的 JSONL、滚动 health、矩阵窗口和触发路径分别复算。J06 LED 回程使用同板计数器。J09 看队列和热状态。交付三帧手算、脚本与一组失败输入。
