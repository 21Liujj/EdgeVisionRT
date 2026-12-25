---
name: edgevision-track
description: J04 / J05 手与物品实例的时序连续性。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J04 / J05 手与物品实例的时序连续性

[阶段入口](../../../projects/edgevision/docs/aerial-indoor.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

检测 ID、跟踪 ID 和事件 ID 分离。用时间戳、位置、掩膜交叠和类别约束做一对一关联。记录阈值、未配对代价和身份有效期。

构造同类物品交换、遮挡拿起、放回、手离场和设备换代。跟踪断裂与身份交换分开计数。目标关联不可靠时清除提交资格。

对照逐帧几何与跨帧关联，在固定序列上同时报告 ID 错误、选错目标、恢复和延迟。

现有实现 `tracking.py`（基线）与 `tracking_reid.py`，对照协议 `tools/j04_tracking.py`（journal EV-J04-004）。
