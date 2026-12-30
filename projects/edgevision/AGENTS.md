# 机器人感知开发索引

**主机入口**　[RTX 5070 隔离环境](docs/host-5070.md) · J04 独立留出与排序 `inspection` · J10 权重与同图复用 `vlm-agent` · J11 匿名清单 `datasets` 与评分 `task-eval` · 公开站点 `showcase`。主机成绩与板端分列。

在 `projects/edgevision/` 工作。按任务选下表中的一个短名，读仓库根 `.agents/skills/edgevision-<短名>/SKILL.md`。例如定位 INT8 精度损失读 [quantization](../../.agents/skills/edgevision-quantization/SKILL.md)。技能中的项目路径从本目录算起。跨模块再按故障边界补读。

**当前交接**　[12 月 30 日验收表](docs/home-2026-12-30.md)列出实板、模拟和未测范围。主实验用公开机器人视频，USB 相机只调设备链路。任务完成召回仍为 0/21。用户已暂停板端诊断 Agent 和策略扩展，保留实验记录，接手时不自动启动。不要把查进度理解成启动设备或继续开发。

| 范围 | 按问题选择技能 |
|---|---|
| 进度与交付 | 接手 `resume`，实验复算 `evidence`，撤手证据复算、相机长稳预检与恢复 `delivery` |
| J01 / J08 推理 | 同图双端或 COCO `replay`，模型来源与转换 `model`，PTQ、DFL 精度回退与逐层误差 `quantization`，CUDA 与 TensorRT `gpu-inference` |
| 设备与运行时 | V4L2 `capture`，UVC 内核 `kernel-trace`，时钟与帧龄 `timing`，状态机与取消 `core-control` |
| J02 / J12 几何 | 相机和桌面 `calibration`，裁剪与坐标恢复 `roi`，统一调度的深度图、目标区域与近景网格 `rgbd` |
| J03–J05 感知 | 关键点 `pose`，分割、小瓶按需补推、连续性与机器人目标漏检 `inspection`，身份与遮挡 `track`，手势 `gestures`，手物事件 `hand-object` |
| J06 F407 | FreeRTOS/DMA 独立目标、UART 重开、租约恢复、IMU 审计与复位检查 `comms`，USB-CAN 与 Modbus `industrial-bus` |
| J07 输出 | C++ 结果契约 `sdk`，ROS 2 / MCAP `ros2`，LCD 与以太网 `display` |
| J09 / J10 | 多模型调度、首周期平衡及可选端边对照 `scheduling`，本地千问与可选语义卸载 `vlm-agent`，只读诊断与 MCP `diagnostics` |
| J13 → J11 | 光轮与 DROID 接入 `datasets`，逐帧到轨迹提示 `robot-flow`，任务盲评与完成召回 `task-eval` |
| J14 / J15 | 展示站实测卡片与离线审阅 `showcase`，示教与实物扩展 `manipulation` |

## 证据与改动

- 当前进度只查 [aerial-progress](docs/aerial-progress.md) 对应行，验收条件查 [aerial-roadmap](docs/aerial-roadmap.md)。旧 M 系列和早期 J 编号按原日期解释。实测区分仿真、离线、实板与长稳。
- 单一相机所有者，控制统一入口，逻辑超时不能提前释放在途 GPU 内存。保留上游许可证、冻结版本 `45da40a8` 与 gitlinks。用目标级 C++17。若改子模块，先提交个人 fork 再更新引用。
- 板上可能是独立 HEAD 加源码，核实实际构建输入。保留原工程、迁移来源哈希及 Windows 大小写差异。遵守[根工作区规则](../../AGENTS.md)。
- 新证据更新 [验收](docs/progress.md)、[交接](docs/learning_checkpoint.md) 和 [贡献](../../UPSTREAM.md)。故障正文放 [journal](docs/debugging_journal.md)。新增独立工作流时配套技能，已有模块在原技能中更新。
