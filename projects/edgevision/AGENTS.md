# EdgeVisionRT · 机器人多模态视觉感知与操作理解开发入口

**2026-12-27 当前方向**　[公开机器人数据](docs/j13-public.md)是主要实验输入。优先 J13 + J10/J11，硬件并行 J06。USB 和 IMX415 仅承担各自平台的设备链路验证。不要把个人实拍任务或重做桌面标定设为离线实验前提。以下早期阶段说明按[最新台账](docs/aerial-progress.md)更新理解。

**2026-12-25 · perception-v2 · ACTIVE J01**　[完整任务](docs/aerial-claude.md) · [业务进度](docs/aerial-progress.md) · [路线](docs/aerial-roadmap.md) · [知识清单](docs/vision-knowledge.md)

- 固定 USB 相机理解室内物体、手物操作和任务结果。J10 [模型级优化](docs/aerial-vlm.md)与 J11 [任务判断和数据闭环](docs/aerial-task.md)属 P0。J14 验收长稳，J15 另立项。J01 先在 5070 主机与 Jetson 做固定图回放、真实相机和时序基线。STM32F407 在 J06 接入外部测量。按[架构](docs/aerial-indoor.md)、[采集协议](docs/aerial-data.md)和[指标](docs/aerial-metrics.md)执行。
- 首轮按 resume、replay、capture、timing、model、gpu-inference、evidence 选读。原版、等价适配、单项变体、回退分组，保留业务问题、源码、实测分母和可复算证据。以独立版本记录[实验卡](docs/aerial-experiment.md)。
- 仓库根目录的 .agents/skills 为正文。修改后同步 .claude/skills，在 Git 根用 git diff --no-index -- .agents/skills .claude/skills 核验。归档入口见[历史路线](docs/archive/2026-12-24-wheeled.md)。

## 工程基线与证据

- 验收状态：[progress](docs/progress.md)，只读相关阶段。
- 开发交接与旧阶段现场：[learning_checkpoint](docs/learning_checkpoint.md)。历史暂停时间和成绩以原日期为准。
- 工程问题唯一正文：[debugging_journal](docs/debugging_journal.md)，按 ID/关键词查阅。
- 复用、修改、新增：[UPSTREAM.md](../../UPSTREAM.md)；用户规范在 `projects/edgevision/docs/spec/`，按领域选读。

## 按任务选技能

| 任务 | 入口 |
|---|---|
| 状态核查、恢复开发与证据交接 | [resume](../../.agents/skills/edgevision-resume/SKILL.md) |
| J01 固定输入与独立回放，J11 片段与数据质检 | [replay](../../.agents/skills/edgevision-replay/SKILL.md) |
| V4L2 单一所有者、帧池、采样与相机恢复 | [capture](../../.agents/skills/edgevision-capture/SKILL.md) |
| J01 / J06 / J09 时间戳、分位数、帧龄与外部时序 | [timing](../../.agents/skills/edgevision-timing/SKILL.md) |
| 模型来源、训练、数值一致性与 X01 轻量化 | [model](../../.agents/skills/edgevision-model/SKILL.md) |
| TensorRT、CUDA 异步流水线、显存与多模型干扰 | [gpu-inference](../../.agents/skills/edgevision-gpu-inference/SKILL.md) |
| 任务路由、取消、超时与实际资源回收 | [core-control](../../.agents/skills/edgevision-core-control/SKILL.md) |
| 实验卡、配对对照、独立复算与教学 | [evidence](../../.agents/skills/edgevision-evidence/SKILL.md) |
| J02 内参、畸变、桌面单应与坐标误差 | [calibration](../../.agents/skills/edgevision-calibration/SKILL.md) |
| J03 / J04 旋转 ROI、裁剪和坐标逆映射 | [roi](../../.agents/skills/edgevision-roi/SKILL.md) |
| J03 人体 Pose、掌框、手性、21 点关键点与遮挡评估 | [pose](../../.agents/skills/edgevision-pose/SKILL.md) |
| J04 实例分割、桌面锚点和目标选择评分 | [inspection](../../.agents/skills/edgevision-inspection/SKILL.md) |
| J04 / J05 手与物品实例的时序连续性 | [track](../../.agents/skills/edgevision-track/SKILL.md) |
| J05 手势时序、指示、停留、确认与取消 | [gestures](../../.agents/skills/edgevision-gestures/SKILL.md) |
| J05 手物事件与时序模型、J11 任务判断 | [hand-object](../../.agents/skills/edgevision-hand-object/SKILL.md) |
| J06 F407 定时器、UART DMA、FreeRTOS 与光学回执 | [comms](../../.agents/skills/edgevision-comms/SKILL.md) |
| ROS 2 接口、执行器、时间窗口与慢订阅验证 | [ros2](../../.agents/skills/edgevision-ros2/SKILL.md) |
| L4T、UVC 追踪、驱动归因与可逆回退 | [kernel-trace](../../.agents/skills/edgevision-kernel-trace/SKILL.md) |
| J10 Qwen3-VL 模型优化、EdgeQwen SDK、J11 语言定位 | [vlm-agent](../../.agents/skills/edgevision-vlm-agent/SKILL.md) |
| J07 / J14 SDK、设备恢复和长稳交付 | [delivery](../../.agents/skills/edgevision-delivery/SKILL.md) |
| J12 单目、公开 RGB-D 配准、点云和 6DoF 位姿 | [rgbd](../../.agents/skills/edgevision-rgbd/SKILL.md) |
| J13 示教回放与 J15 实物扩展 | [manipulation](../../.agents/skills/edgevision-manipulation/SKILL.md) |

## 跨领域约束

- 感知工程依赖已验证的 Jetson 推理库，保留上游许可证及版本。冻结上游 `45da40a8` 及 gitlinks；
  本仓库的感知业务代码在 `projects/edgevision`，C++17 按 target 启用，不改上游全局标准。
  修改子模块须先提交个人 fork，再更新 gitlink。
- 一个相机 owner；控制入口统一。GPU 物理完成前保留在途内存；逻辑超时不归还 slot。
  host fixture、真实硬件、性能和长稳分别验收。M0–M8 范围不因投递时间缩减。
- 原来的 EdgeVisionRT、jetson-stm32F407 及未提交成果保留；迁移记录精确 donor hash。
  板端工作区可能是固定 HEAD 加 SFTP 源码，以实际构建输入和哈希为准，禁止 blanket clean/reset。
- 不提交凭据、权重、engine、私有照片或完整 bag。原始失败不覆盖；问题正文只写固定 journal。
  改动完成后按实际结果更新 progress、checkpoint、贡献记录和相关技能，不在本文件堆历史日志。
- Windows 完整检出可能出现上游大小写碰撞噪声（`docs/html/XML_8h*`、Python Jetson 路径、utils）。
  不暂存、不反转这些噪声；精确暂存个人改动。真实问题和未完成项必须如实记录。

用户当前指令与已有授权优先；领域技能不扩大授权、不凭空增加确认流程。
