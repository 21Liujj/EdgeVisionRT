# 从相机到任务结论 · 室内操作感知架构

**实验入口更新**　算法优先从 [J13 公开机器人数据](j13-public.md)输入，按源轨迹携带视角、时间和可用状态。机器人夹爪独立建模。下文的人手与移杯规则用于既有回归，USB 和 IMX415 各自只验设备链路。

[路线](aerial-roadmap.md) · [算法与源码](aerial-decisions.md) · [事件和数据](aerial-task.md) · [资源与模型](aerial-vlm.md) · [SDK](aerial-job-extensions.md) · [验收](aerial-metrics.md)

## 演示任务

两只杯子并排，只有一只带蓝色标签。先指示、确认或取消，再由人移动一只杯子。用户问“蓝色标签的杯子到红区了吗？”程序须说明选中了哪个实例、移动证据、最终位置和是否能判定。画面变化、目标身份和任务完成分别记录。移动物体的人可以离开画面，证据仍需可重放。

```mermaid
flowchart TD
  PC["RTX 5070 · 训练、转换与独立评测"] -->|模型与固定输入| G
  Cam["单目 USB 相机"] --> C["UVC / V4L2 · 帧租约和时钟"]
  C --> G["Jetson · TensorRT / CUDA 有界调度"]
  G --> H["J03 人体姿态与手部 21 点"]
  G --> O["J04 物体掩膜与实例 ID"]
  K["J02 标定与有效区"] --> O
  H --> E["J05 手物关联、事件与轨迹"]
  O --> E
  E --> S["J07 C++ SDK / ROS 2 实时输出"]
  O -->|编号快照| V["J10 Qwen3-VL 按需语义请求"]
  Q["指令"] --> V
  V -->|候选或拒答| T["J11 任务判定、片段与质检"]
  E --> T
  T -->|带证据的任务结果| S
  T -->|人工复核后的难例| PC
  F["J06 F407 · 定时器、UART DMA"] -->|LED 刺激| Cam
  G -->|带序号回执| F
  F -->|诊断与时间质量| S
```

## 同一帧如何流转

1. **采集与推理。** 相机由一个采集者持有。为每帧写入会话、代次、序号、时间和成像模式。手与物共享有界帧池。异步任务保持租约直到 GPU 物理完成。两路频率不同时记录时间差，超过登记容差时不融合。
2. **场景与操作。** 维护物体实例、可见状态和带坐标系的左右、邻近、区域内等关系。手指与物体接近可生成候选，拿取和放置需多帧证据。指示只作显式选择入口。人手暂离后继续跟踪物体。
3. **快慢路径。** 视觉结果持续发布。独立进程从同一采集者得到只读快照和候选清单，按预算运行视觉语言模型。模型返回的 ID 只在原会话、原候选集合和有效期内有效。过期、崩溃和资源不足均保留原因，实时发布不等待回复。
4. **结论与数据。** 根据当前轨迹和指令约束计算初末状态。证据不足返回 UNKNOWN。历史查询只能引用历史证据，禁止覆盖当前状态。事件前后保留有界片段供审查，质检写盘慢时记录缺失并优先保障采集。
5. **硬件回路。** F407 接收匹配刺激的回执，独立验证响应时序和故障恢复。当前无电机或抓取命令。5070 不参与在线判定。

## 输出协议

| 层次 | 建议字段 | 约束 |
|---|---|---|
| 帧 | session_id、generation、frame_id、sequence、source、clock、mono_ns | 每次采集会话可追溯。检测无框也有完成记录 |
| 手 | hand_id、handedness、landmarks、visibility、gesture | 记录镜像约定、ROI 逆变换和缺失点 |
| 物 | instance_id、class、mask、anchor、calibration_id | 实例限定会话。遮挡后重识别保留证据与不确定性 |
| 事件 | event_id、type、hand_id、instance_id、start_ns、end_ns、evidence_frames、status、reason | 同一操作一次提交。候选、确认、取消、拒绝和过期可回放 |
| 空间 | frame、unit、xy、valid、uncertainty | 以像素为起点。平面位置限定标定有效区域，未知值为空 |
| 场景 | scene_id、relations、coordinate_frame、source_frames、valid_until | 记录关系依据、时刻、有效范围，未知位置为空 |
| 任务 | task_id、target_id、goal、observed_state、verdict、reason、evidence_frames | 保留语义回答与最终裁决，允许复查冲突 |
| 片段 | episode_id、event_ids、t0、t1、quality_flags、review、split | 真值、自动标注和状态估计分开保存 |

表内字段是拟议接口。单目相机不能从二维重叠确认接触力，也不能单凭一次平面投影给悬空杯子赋予公制高度。相关测试见[空间几何](aerial-robotics.md)和[机器人数据回放](aerial-manipulation.md)。
