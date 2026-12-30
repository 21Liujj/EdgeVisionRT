# EdgeVisionRT · 基于 Jetson Orin Nano 的机器人多模态视觉感知与操作理解系统

**2026-12-27 · perception-v2 · J13 公开数据实验与 J06 设备联调**

EdgeVisionRT — Embedded Multimodal Perception for Robotic Manipulation

[四页说明书](https://github.com/21Liujj/jetson-inference/blob/b0a7aaf689f49eaaae157bb496c076a7555c9a44/projects/edgevision/docs/vision-overview.pdf) · [架构与输出](aerial-indoor.md) · [进度](aerial-progress.md) · [J01 施工单](aerial-claude.md) · [知识清单](vision-knowledge.md#focus) · [岗位交付](aerial-job-extensions.md)

<a id="mission"></a>
## 用一条指令贯穿全项目

> 把蓝杯放到银色碗里。机器人完成了多少？

以[公开数据实验](j13-public.md)串联 J13、J05、J10、J11 与 J14。光轮智能的数据用于双视角和动作状态对齐，RoboReward 中的机器人视频用于任务进度评估。操作员移杯到红区的旧案例保留作规则回归。无需用户实拍机器人场景。USB 相机用于 Jetson 采集、内核、传输和恢复调试，IMX415 在 RK3588 工程单列同类验证。仿真示范、真机录像、重标或截短样例、实时链路均分组报告。

<a id="questions"></a>
## 三个核心问题

| 问题 | 第一组对照 | 验收证据 |
|---|---|---|
| Q1 如何看清环境，确定物体在哪里？ | 检测框 → 实例掩膜 → 时序关联与平面锚点 | 同类实例错接、遮挡恢复、掩膜 IoU、独立检查点误差及无效比例 |
| Q2 如何理解人的操作、语言目标和任务结果？ | 几何规则与状态机 → 时序模型 → 带同帧证据的 Qwen | 目标选择、事件 F1、错报完成、拒答与覆盖率、可用片段和难例回放 |
| Q3 8GB 上如何及时输出、正确恢复？ | 单模型 → 手物协同 → 语义请求干扰与降级 | 帧龄、P95/P99、最长无新结果、内存、功耗、外部回执、故障后的第一帧 |

<a id="priorities"></a>
## 先后顺序和硬件

- **先取得可复用输入。** J01 用 RTX 5070 12GB / 64GB 主机做 CPU 参考与真实 GPU 执行，Jetson 运行同图 TensorRT 和 USB 全窗。留存可在板端独立复算的证据。周末无需 5070，优先做 J02 标定和 J06-C0/C1 串口。二者独立计分。
- **先交付可解释结果，再测模型收益。** J03 与 J04 可并行，J05 合并，J07 输出。J08 在姿态基线后开展。J10 可先核验 M7 资产及单模型数据，在线协同依赖 J09 资源测量。J11 复核最终状态并制作训练和回归样本。
- **P0 必交，P1 扩展，P2 另立项。** J13 提前作为 P0 输入。物理 CAN 计划外接 USB-CAN，设备未到时可复跑软件台架。J12 可用公开 RGB-D 并行验证，J15 独立立项。
- 时间分配建议为视觉与空间几何 30%、TensorRT / CUDA 与推理系统 25%、多模态模型 20%、操作理解与数据闭环 15%、F407 / ROS 2 与联调 10%。按实际失败调整。

<a id="route"></a>
## J01–J15 阶段表

2026-12-29 增补 · J09 与 J10 保持纯端侧 P0，Jetson 独立完成感知与按需语义推理。两阶段共用[端边协同推理 P1 对照](aerial-vlm.md#edge-option)。仅限有授权局域网和 5070 的开发环境，独立记录收益与断网代价，不设为 J11 或 J14 前置条件。

| 阶段 | 优先级 | 任务与算法 | 前置条件和退出证据 |
|---|---|---|---|
| [J01](aerial-claude.md) | P0 | 双端基线 · 复用 M3 YOLOv8n、ONNX、TensorRT、V4L2 | 同图张量及框差异、真实 USB、独立统计、失败样例与离线交接 |
| [J02](aerial-robotics.md) | P0 | 视觉几何 · 内参、去畸变、单应、ArUco / PnP | 固定成像模式。留出毫米误差、漂移失效、已知尺度标记位姿核对 |
| [J03](aerial-decisions.md) | P0 | 人体与手部姿态 · YOLOv8n-Pose、MediaPipe 21 点、One Euro | J01 图像。分别核对人体 OKS、手指 PCK、抖动和滤波滞后 |
| [J04](aerial-decisions.md) | P0 | 物体与场景 · RTMDet-Ins-tiny、轻量实例关联 | J01 图像，定位用 J02。对照框与掩膜、ID 交换和遮挡后恢复，记录物体关系 |
| [J05](aerial-indoor.md) | P0 | 手物交互与操作理解 · HOI、匈牙利匹配、FSM、因果 TCN | J03+J04。同一留出集对比规则和 5070 训练模型，板端输出拿取、移动、放置和不确定事件 |
| [J06](aerial-robot-comms.md) | P0 | STM32F407 · UART、DMA、FreeRTOS、定时器 | C0/C1 可先行。串口 RTT、LED 光学回路、掉线复位各有独立证据 |
| [J07](aerial-job-extensions.md) | P0 | C++ SDK、ROS 2、MCAP、RViz | J05 事件。独立消费者、录放一致性、慢订阅和取消，接入 J06 时带时钟质量 |
| [J08](aerial-cross-platform-ai.md) | P0 | 跨平台优化 · Pose、图重写、INT8、算子分析 | J03 基线。共同参考、单变量对照与回退。按误差验证蒸馏等候选 |
| [J09](aerial-vlm.md) | P0 | 多模型实时系统 · CUDA Stream、内存池、调度 | J04/J05/J07。单路和并发压力下的延迟、内存、热状态、拒绝和恢复。可选对比端边调度与断网降级 |
| [J10](aerial-vlm.md) | P0 | Qwen3-VL-2B-Instruct 部署与模型优化 | 复用 M7，实测原版与至少一项模型级变体，取证精度、首 token、资源和对实时流的影响。可选同源模型远端语义复核 |
| [J11](aerial-task.md) | P0 | 任务理解与数据闭环 · 语言定位、完成判断、动作切片、质检 | J05/J07/J10。分辨错拿、未完成与不可判，导出片段、人工复核和留出集回归 |
| [J12](aerial-robotics.md) | P1 | 单目相对深度、公开 RGB-D、点云、6DoF | J02+J04。先做单目和公开数据回放。分栏报告深度来源、配准和位姿真值 |
| [J13](j13-public.md) | P0 | 主实验数据 · 光轮智能、RoboReward、DROID、LeRobot | 记录版本、许可、源轨迹和时间轴。盲评任务进度，独立核对指令与截断对照 |
| [J14](aerial-metrics.md#delivery) | P0 | 交付与长稳 · 回归、功耗、故障恢复、SDK | 冻结 P0 路径，独立复算，分轮完成 30 分钟、2 小时、12 小时及故障演示 |
| [J15](aerial-manipulation.md) | P2 | 实物操作另立项，本项目不做 VLA | 当前交付止于感知和理解，实物执行及干预另定验收 |

## 工程边界

RK3588 关注人像跟拍、人物重捕、构图与成片。Jetson 关注物体、手、空间关系和任务结果。当前跨板主对照为 YOLOv8n-Pose。[EdgeCamOS 公开交接](https://github.com/21Liujj/EdgeCamOS/blob/main/docs/release/HANDOFF_S5B.md)安排稳像与遮挡重入。Qwen3-VL-2B-Instruct 在 Jetson J10 独立推进，RK 同源对照只保留为条件性扩展。

每次优化先写业务失败，再定位函数和算子。按 U 原版、E 等价适配、V 单项修改、R 回退保留原始数据、精度、任务收益、失败与代价。见[实验卡](aerial-experiment.md)、[数据规范](aerial-data.md)、[统计口径](aerial-metrics.md)。旧版 J11 长稳改到 J14，示教回放和实物执行分别归 J13 与 J15。历史实验按原版本解释。
