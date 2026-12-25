---
name: edgevision-manipulation
description: J13 机器人示教回放和 J15 实机扩展。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J13 机器人示教回放和 J15 实机扩展

[阶段入口](../../../projects/edgevision/docs/aerial-manipulation.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

J13 按原轨迹隔离 DROID、RoboReward，核对 LeRobot 观察与动作时间，分开真实失败、截断、改写指令和人工示范。无需机械臂。J15 单独立项后才涉及手眼标定、VLA 与执行反馈。

先审查时钟与坐标可用性、示教授权、轨迹完整性和操作平台。严格区分预测动作、执行反馈和实际任务结果。

以任务分割离线示教，检查时间错位、未来信息泄漏和未见场景。先做回放与受限评测，再按具体授权处理实体执行。

交付数据字典、失败回放、边界与回退。P1 回放和 P2 实机扩展独立记录，均不阻塞 J14 的 P0 交付。
