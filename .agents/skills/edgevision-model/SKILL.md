---
name: edgevision-model
description: 模型来源、训练、数值一致性与 X01 轻量化。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# 模型来源、训练、数值一致性与 X01 轻量化

[阶段入口](../../../projects/edgevision/docs/aerial-decisions.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

J01 查 M3 合约、标签表和 ONNX 指纹。固定真实 RGB、letterbox、张量布局、阈值、NMS、框回映与容差。先比较 FP32 参考与板端张量，再测留出标签。仅有输出一致性不能给准确率。

J03–J05 冻结分组划分与标注版本，保存训练配置、随机种子、权重、导出脚本、学习曲线与分桶误差。查首个偏差层，记录算子回退与实际精度。

J08 按 [同源协议](../../../projects/edgevision/docs/aerial-cross-platform-ai.md) 比较 X01-A YOLOv8n-Pose 原图与 P3b 等价改写。J10 的 X01-B 只比较同源 Qwen3-VL-2B-Instruct，双板证据缺失时明确待验。普通 YOLOv8n 仅为 J01 和历史回归。每次只改变一个导出、量化或模型变量，重新测错选、定位误差、时延和功耗。
