---
name: edgevision-gestures
description: J05 手势与连续操作时序建模。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J05 手势与连续操作时序建模

[阶段入口](../../../projects/edgevision/docs/aerial-indoor.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

在 5070 上训练因果 TCN，冻结人、场次、物体组合的留出划分，与 FSM 对照。对接近、拿取、移动、放置、撤回单列事件得分。用前缀回放验证判断不引用未来帧，在 Jetson 上重新测端到端延迟。

先用关键点几何和时间阈值定义候选、停留、确认、取消与冷却。以采集时间累计，禁止把固定帧数当固定时长。

对照轻量 TCN 或 GRU 时检查仅用历史窗口、采样间隔、缺失关节与训练测试人员隔离。锁定触发阈值后测试。

回放停顿、擦过、抖动、取消与确认冲突、掉帧、长遮挡。每个有效动作仅提交一次，给出决策延迟、负例误触发和漏报。
