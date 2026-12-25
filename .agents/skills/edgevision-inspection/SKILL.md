---
name: edgevision-inspection
description: J04 物体实例分割、空间关系和遮挡恢复。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J04 物体实例分割、空间关系和遮挡恢复

[阶段入口](../../../projects/edgevision/docs/aerial-metrics.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

优先对照 RTMDet-Ins-tiny 与框基线，验证动态掩膜头和部署回退。每个实例保留坐标系、锚点、关系和可见期限。5070 上的开词表候选及辅助掩膜须经人工核对。

固定相同画面、物品类别和目标标注，以框距离为对照。分开比较软掩膜、阈值、裁剪、逆变换和桌面锚点。

测试两同类、相互遮挡、反光、边缘出画、空桌和无效标定。记录 mask IoU、漏检、实例混淆、位置误差和拒绝原因。

评分器独立读取真值，不使用推理候选作为标签。记录置信度调整对选对率、误选和拒绝的联动。

现有实现 `tools/j04_instances.py`：纯 PyTorch RTMDet-Ins-tiny（BN eps 必须 1e-5），改网络须重跑 M3 200 张对真值验收（journal EV-J04-001/002）。
