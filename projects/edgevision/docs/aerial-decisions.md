# 技术选型与二次开发边界

[路线](aerial-roadmap.md) · [历史验收](progress.md) · [上游记录](../../../UPSTREAM.md)

<a id="deep"></a>
## 优先读已有代码

| 需求 | 基础与入口 | 个人工作与对照 |
|---|---|---|
| 相机取帧、调度与故障 | [采集](../tools/capture_inference_probe.cpp)、[任务管理](../src/task_manager.cc)、[M4](m4-uvc-trace.md) | 不改变 FrameLease 生命周期。补全输入清单、同图回放、故障分母和独立重算。用旧探针做同配置对照 |
| 模型与数值 | [M3 合约](../models/yolov8n-coco.json)、[Python 参考](../tools/yolo_reference.py)、[张量探针](../tools/yolo_tensor_probe.cpp) | 从杯瓶框验证输入输出，检查解码、插值、NMS 与坐标映射。手和掩膜另建合约 |
| 预处理与调度 | [CUDA 预处理](../src/inference/cuda_letterbox.cu)、[流水线](../src/inference/gpu_yolo_pipeline.cc) | 先验证单模型，再看共享数据和双模型竞争。按帧核对实际完成与错误回收 |
| 消息与服务 | [ROS 节点](../ros2/edgevision_ros/src/edgevision_node.cpp)、[矩阵](../tools/run_ros_matrix.py) | 保留原节点和接口，新增事件、校准、诊断和回放适配。分离推理与发布耗时 |
| 语言定位与模型优化 | [M7](m7-agent.md)、[VLM 桥](../apps/vlm_bridge.cpp) | 同帧授权快照按需问答。保持检测优先、丢弃迟到结果、保留拒答。先测旧串行基线 |

## 从业务失败选择算法

| 阶段与故障 | 起点和候选修改 | 怎么判断是否值得保留 |
|---|---|---|
| J01 同图框不同 | 固定 M3 YOLOv8n，比较解码 RGB、输入张量、原始输出、NMS 与逆映射 | 锁定首个偏差位置。杯瓶框只验基础链路 |
| J02 杯子投影偏移 | 相机内参、去畸变、平面单应。另用已知尺度 ArUco 或 AprilTag 做 PnP，足量对应点时用 RANSAC | 核对中心、边缘检查点和坐标轴，分别报告平面位置和已知物体位姿 |
| J03 手指抖动或被遮挡 | YOLOv8n-Pose 给人体关键点和跨板对照，MediaPipe Hand Landmarker 给 21 点。检查旋转 ROI、手性和逆变换，再对比 One Euro 滤波。RTMPose-Hand 作备选 | 分开报告人体 OKS、可见手指 PCK、静止抖动、动作滞后和可用率。手部特写与全身片段分开准备 |
| J04 同类杯子相互遮挡 | 框与掩膜同图对照。优先验证 [RTMDet-Ins-tiny](https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/README.md) 的动态掩膜头、坐标回映、TensorRT 支持和 CPU 回退 | 用 Kalman 短期预测与匈牙利匹配，比较位置、外观和掩膜的增量。记录错接、遮挡恢复、掩膜收益及后处理耗时 |
| J04 固定类别覆盖不足 | 5070 先用 Grounding DINO 生成开放词汇候选，MobileSAM 提供精细掩膜候选，人工复核后使用 | 单独比较新增召回、错检与标注时间。只在 Jetson 实测支持且有任务收益时加入端侧 |
| J05 把经过当成完成 | 最近框 → 指尖与掩膜距离 → 共运动与滞回 FSM。5070 训练因果 TCN，导出 ONNX 后在 Jetson 复测。GRU 仅作有明确假设的替换对照 | 同批负例与同一时间预算下比较事件 F1、错拿、漏报、误触发和延迟。用序列前缀检查未来帧泄漏 |
| J08–J11 资源和语义冲突 | 见[同源模型](aerial-cross-platform-ai.md)、[Qwen 优化](aerial-vlm.md)和[任务判定](aerial-task.md) | 在同一留出指令和并发负载下统计净收益、错误完成、拒答率和最长空窗 |

模型名称表示候选。核查上游许可、原始版本、导出脚本、算子支持和引擎精度后再确定默认实现。先保留最简单的业务对照。

## 保留可解释的修改

候选库先登记许可证、原始 commit、模型与导出图哈希、训练来源、测试脚本，再做等价移植。改动记录到函数、耗时和任务错误。输入、精度、硬件或采样方式同时变化时仅报系统差异。求职材料区分已有代码、个人补丁、规划和真机证据。
