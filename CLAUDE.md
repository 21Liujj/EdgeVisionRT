# EdgeVisionRT · Claude Code 主仓

@projects/edgevision/AGENTS.md

**2026-12-25 · perception-v2 · ACTIVE J01**　以[完整 J01 提示词](projects/edgevision/docs/aerial-claude.md)为执行入口，先查[当前台账](projects/edgevision/docs/aerial-progress.md)。只在用户要求开发时实施。

**分日任务**　[12 月 25 日 J01 双端与离线交接](projects/edgevision/docs/prompts/J01_2026-12-25_dual-platform-and-handoff.md) · [12 月 26–27 日标定与串口](projects/edgevision/docs/prompts/Weekend_2026-12-26_27_J02-calibration-and-F407.md) · [接管提示词](projects/edgevision/docs/prompts/HANDOFF.md)

- 主机 RTX 5070 做数据、数值参考和独立重算，Jetson Orin Nano 8GB 做同图和 USB 相机在线测量。当前阶段无需 MCU，J06 才接 STM32F407。
- 按需读取 [resume](.claude/skills/edgevision-resume/SKILL.md)、[replay](.claude/skills/edgevision-replay/SKILL.md)、[capture](.claude/skills/edgevision-capture/SKILL.md)、[timing](.claude/skills/edgevision-timing/SKILL.md)、[model](.claude/skills/edgevision-model/SKILL.md)、[gpu-inference](.claude/skills/edgevision-gpu-inference/SKILL.md)、[evidence](.claude/skills/edgevision-evidence/SKILL.md)。后续按 [感知工程规则](projects/edgevision/AGENTS.md) 选读。
- Git 根的 projects/edgevision 为个人工程。原始输入和实验分别在外层 datasets/perception 与 evidence/perception/J01/<run_id>。保留旧工程、用户修改与各端原始证据。禁止无授权提交外部内容。

全案覆盖 J01–J15。J10 模型优化和 J11 任务判定、数据质检为 P0，J14 负责交付。J01 仅做双端与 USB 基线。周末专项以 J02 和 J06-C0/C1 为限，不能将串口测通记为完整硬件时序验收。
