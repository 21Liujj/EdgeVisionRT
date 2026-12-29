---
name: edgevision-rgbd
description: J12 公开 RGB-D 配对、区域深度、无效值处理与空间位姿验证。
---

# J12 区域深度与空间扩展

在 `projects/edgevision/` 查[公开回放](../../../projects/edgevision/docs/j12-rgbd.md)与 `tools/j12_rgbd.py`。本轮覆盖已配准图像的区域读数，点云和物体 6DoF 另看 `docs/aerial-robotics.md`。

- 先跑 `python3 -B tests/test_j12_rgbd.py`。回放需 NumPy、OpenCV。原包留在仓库外，用 `python3 -B tools/j12_rgbd.py prepare --archive "$ARCHIVE" --out "$NEW"` 验证摘要并提取配对。
- 用 `python3 -B tools/j12_rgbd.py run --root "$NEW" --out "$REPORT"` 写新报告。TUM Freiburg1 desk 按时间差小于 20 ms 一一配对，首 30 对每米 5000 单位。Redwood 按 `rgbd.match` 取 5 对，每米 1000 单位。
- 每条流独立创建 `Depth`，向 `step` 传单通道 uint16 深度图、递增帧号和正确的 `scale`。ROI 右下界不包含，剔除 0 和 65535。有效占比不足 50%、越界或旧帧返回无效，不能沿用前值。
- `depth_m` 为区域中位数，`near_m` 为最近秩 P10，均沿相机光轴。35 帧中心区域通过排序复算，仅验证取值与换算，缺独立距离真值。
- 单目无尺度只报相对远近，深度或标定失效退回像素。实机另验彩深同步、外参和坐标方向。相机轨迹不能当物体位姿真值，回放不下发控制。

米制整图由 `tools/j12_map.py` 每帧生成一次，`tools/j12_replay.py` 通过 J09 取同帧框，`tools/j12_check_map.py` 独立查表和直方图复算。补测 `tests/test_j12_map.py`，关注缺帧、配准、时差以及重复帧。

单目 `tools/j12_mono.py` 使用 MiDaS v2.1 Small ONNX（归一化内置），`relative_inv` 仅表同帧远近，禁止写成米数。`tools/j12_order.py` 以配准图作独立参考，评 10 cm 及以上点对顺序。运行 `tests/test_j12_mono.py`。

[近景网格](../../../projects/edgevision/docs/j12-near.md)用 `python3 -B tools/j12_near.py --verify evidence/2026-12-30/j12-near-jetson.json`。NearGrid 仅订阅同帧米制 depth，覆盖不足返回未知。按格统计近景，不作通行或制动判断。
