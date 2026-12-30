---
name: edgevision-inspection
description: J04 机器人操作物体漏检、RTMDet 实例分割、掩膜解码、桌面锚点与后处理优化。
---

# J04 物体实例与定位

- 在 `projects/edgevision/` 用 `tools/j04_instances.py` 评估 RTMDet-Ins-tiny。网络与动态掩膜解码见 `perception/edgevision_perception/rtmdet_ins.py`，保持 BatchNorm 的 eps 为 1e-5。
- 用同一批有许可的 COCO 图和独立真值比较框、掩膜及接触锚点。记录类别、阈值、坐标逆映射、漏检和实例混淆。候选掩膜不可充当真值。
- 运行 `python3 -B tests/test_j04_instances.py` 检查构造输入。改模型或解码后重跑 M3 200 图，分别报框 AP、掩膜 AP 和逐实例 IoU。
- `tools/j04_optimize.py` 按 `bench`、`accuracy`、`report` 比较 `e0` 与 `gpu-pre`。历史整帧 P95 从 409.6 降至 29.5 ms，功率和 RSS 上升，保留回退。
- 高物体质心和悬空目标不输出桌面毫米位置。无效标定保留像素及原因。相似物长遮挡仍需独立留出集。

## 机器人操作目标漏检

- 按[双端实验](../../../projects/edgevision/docs/j04-robot-misses.md)重放。先跑 `python3 -B tests/test_j04_robot.py`。仅向 `tools/j04_robot_probe.py` 提供匿名 MP4 和对应模型，主机保留真值，用 `tools/j04_robot_score.py` 复算。每轮使用新目录。
- 逐帧核对解码 BGR 和各模型输入摘要。主机 Linux OpenCV 轮子可用 `--ffmpeg-scalar` 排除 CPU 路径差异。YOLO 居中填充，RTMDet 左上对齐，框解码共用 `perception/edgevision_perception/rtmdet_boxes.py` 中的 RTMDet 实现。
- 按片段报告同类命中、候选量和新增与丢失。单个 Primary 框无法评估全图误报、遮挡身份或任务成功。不要把 J05 的杯瓶过滤条件用于评测碗。

[小瓶实验](../../../projects/edgevision/docs/j04-bottle.md)用 `tools/j04_center.py` 对固定中央区补推，`tools/j04_bottle.py --blind` 在板端复核建议框，主机单独评分。先跑 `python3 -B tests/test_j04_bottle.py`。副候选保留来源，不覆盖强框，不作为执行或完成证据。

[候选连续性](../../../projects/edgevision/docs/j04-continuity.md)用 `python3 -B tools/j04_continuity.py --verify evidence/2026-12-30/j04-continuity.json`。分片统计强框、副候选、段长、跳变和中断。全片无目标的内中断可为零。无独立标注时不报命中率。

[union10 按需裁剪](../../../projects/edgevision/docs/j04-union.md)先跑 `python3 -B tests/test_j04_union_bench.py` 及 `python3 -B tools/j04_union_bench.py --verify evidence/2026-12-30/j04-union.json`。整轮含解码与查缓存，未含全图推理。需要独立 center10 时不能省略裁剪。

[J04 独立留出](../../../projects/edgevision/docs/j04-host.md)用 tools/j04_host_data.py 固定轨迹，再运行 tools/j04_host.py 拟合和复核。按相同候选预算报命中和最长漏检。运行 python3 -B tests/test_j04_host.py。
