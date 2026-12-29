---
name: edgevision-resume
description: 续接 EdgeVisionRT 开发，按任务核实阶段、工作区版本与验收证据。
---

# 按需恢复开发

感知工程位于 `projects/edgevision/`，以下路径相对该目录。

1. 从最新用户目标确定一个阶段。按 `AGENTS.md` 选择相关技能。状态查询只读，应用层 Agent 已暂停，不启动服务或模型。
2. 只查 `docs/aerial-progress.md` 当前总览的对应行，如 `rg -n -m 1 '^\| .*J10 ' docs/aerial-progress.md`。需确认退出条件时查 `docs/aerial-roadmap.md` 同阶段。
3. 继续施工查 `docs/learning_checkpoint.md` 的相关小节；核准验收查 `docs/progress.md`。旧 M 系列、旧 J 编号和历史快照分开。文档冲突时核对对应源码和最近证据。
4. 改动前用 `git rev-parse --show-toplevel HEAD` 和 `git status --short --branch -- .` 核对工作区。仅在路径缺失或依赖相关时查稀疏检出、子模块和版本锁。
5. 只打开所需源码、对应测试和一个实验记录。板侧任务另核对运行文件、依赖、既有进程和设备归属。设备不可用时先做离线验证，注明实测范围。
6. 保留用户修改、上游大小写差异和旧板端工作区，避免批量清理或暂存。技能正文在 `../../.agents/skills/`，镜像按仓库要求同步。
7. 交接只列已验、待验、阻塞、证据位置和下一步。新实验归档查 `edgevision-evidence`。

[12 月 30 日实板交接](../../../projects/edgevision/docs/home-2026-12-30.md)集中列出 J01–J14 本轮证据、提交和未测项。FW 1.11 保留，实验背光只在独立目标。物理复位与拔插需单独安排。
