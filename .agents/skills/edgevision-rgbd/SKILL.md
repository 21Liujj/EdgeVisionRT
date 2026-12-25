---
name: edgevision-rgbd
description: J12 单目相对深度、公开 RGB-D 回放和 6DoF。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J12 单目相对深度、公开 RGB-D 回放和 6DoF

[阶段入口](../../../projects/edgevision/docs/aerial-robotics.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

沿用现有相机做相对远近实验。先用公开深度序列验证反投影、RANSAC 平面和 ICP。公开回放不计为实机采集，单目预测不作深度真值。

有实际 RGB-D 数据、内外参、时间对应和独立真值才能报告空间精度。核实深度尺度、无效像素、遮挡与彩色对齐。

用已知物体特征做 PnP 或点云配准，记录坐标方向、可见性、对称性与误差分解。报告有效率、平移、旋转和失败样例。

保持 J02 单目平面路径独立，缺深度时明确降级。
