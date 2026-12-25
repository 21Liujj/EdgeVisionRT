---
name: edgevision-pose
description: J03 人体 Pose、手部 21 点与滤波验证。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J03 人体 Pose、手部 21 点与滤波验证

[阶段入口](../../../projects/edgevision/docs/aerial-decisions.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

YOLOv8n-Pose 人体点位按 X01-A 计 OKS，MediaPipe 掌框与手部关键点按 PCK 分开计。比较 One Euro 前后的静止抖动和运动滞后，区分全身和手部特写。

先查参考模型的权重来源、许可、输入方向、掌框定义和输出顺序，保留原版运行。对齐镜像、左右手、置信度、手指编号和 ROI 回映。

按可见、局部遮挡、小手、左右手交叉分桶。记录 PCK 归一化尺度、阈值、可见分母、指尖误差、静止抖动与丢失时长。无可见点必须拒绝。

训练或导出只改一个变量。交付有许可的脱敏叠图、原始预测、错点归因及对后续选择的影响。

现有实现 `tools/j03_pose.py`（YOLOv8n-Pose + RTMPose-Hand）。SimCC 低分不能可靠指示遮挡（journal EV-J03-002）。
21 点真值评测用 `tools/j03_eval.py`（COCO-WholeBody，非商用研究许可）；端到端瓶颈是手检测召回（EV-J03-003）。
