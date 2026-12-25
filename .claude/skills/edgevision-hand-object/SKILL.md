---
name: edgevision-hand-object
description: J05 手物事件与 J11 操作完成判定。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J05 手物事件与 J11 操作完成判定

[阶段入口](../../../projects/edgevision/docs/aerial-metrics.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

按[任务协议](../../../projects/edgevision/docs/aerial-task.md)区分指定目标、交互过程和最终状态。J05 用同一组留出序列对比 FSM 与因果 TCN。J11 复测错拿、穿越、遮挡和重连，证据不足输出 UNKNOWN。分别报告错报完成、漏报、可判样本覆盖与应拒答样本。

把指尖投影、桌面选择区、候选间隔和目标身份绑定同一批帧。接近、选择、确认、拿取、放回分开标注。仅凭二维相交不能证明拿起。

比较最近框、掩膜距离与时序证据，同一动作只匹配一个真值。双目标接近、手被挡、实例切换、过期、取消和重启必须撤销旧候选。

记录事件 ID、实例 ID、证据帧、起止时间、置信度和拒绝原因。对照错选、拒绝、漏报、多发和响应时间。

现有实现 `tools/j05_interaction.py`：UNKNOWN/CANCELLED 后须等手离开所有物体才重新开段（journal EV-J05-001）。
连续流水线 `tools/j05_pipeline.py`：隐藏轨迹仍算“未离开”，嵌套手框去重（EV-J05-002/003）。
