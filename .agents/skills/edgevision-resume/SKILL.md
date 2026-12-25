---
name: edgevision-resume
description: 状态核查、恢复开发与证据交接。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# 状态核查、恢复开发与证据交接

[阶段入口](../../../projects/edgevision/docs/aerial-progress.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

以 perception-v2 的阶段台账为准。先核对 Git 根、分支、HEAD、未提交改动、稀疏检出、子模块和工作区版本锁。旧同名 J 阶段与 M 系列验收分开。用户查询状态时只读。开发前查任务所需硬件、现存进程和上一轮退出码。

J01 先读 [施工单](../../../projects/edgevision/docs/aerial-claude.md)。在 5070 主机跑原有 CTest，核实实际推理设备。Jetson 查目标机身份、实际编译文件、运行库和相机 owner。入口不可用时先交付回放、单测和可复跑命令。

每轮报告已验、待验、受阻、证据目录与下一条命令。处理意外改动时保留用户差异，不清理其他项目。
