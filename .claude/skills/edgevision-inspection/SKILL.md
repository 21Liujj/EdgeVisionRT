---
name: edgevision-inspection
description: J04 RTMDet 实例分割、掩膜解码、桌面锚点与后处理优化。
---

# J04 物体实例与定位

- 在 `projects/edgevision/` 用 `tools/j04_instances.py` 评估 RTMDet-Ins-tiny。网络与动态掩膜解码见 `perception/edgevision_perception/rtmdet_ins.py`，保持 BatchNorm 的 eps 为 1e-5。
- 用同一批有许可的 COCO 图和独立真值比较框、掩膜及接触锚点。记录类别、阈值、坐标逆映射、漏检和实例混淆。候选掩膜不可充当真值。
- 运行 `python3 -B tests/test_j04_instances.py` 检查构造输入。改模型或解码后重跑 M3 200 图，分别报框 AP、掩膜 AP 和逐实例 IoU。
- `tools/j04_optimize.py` 按 `bench`、`accuracy`、`report` 比较 `e0` 与 `gpu-pre`。历史整帧 P95 从 409.6 降至 29.5 ms，功率和 RSS 上升，保留回退。
- 高物体质心和悬空目标不输出桌面毫米位置。无效标定保留像素及原因。相似物长遮挡仍需独立留出集。
