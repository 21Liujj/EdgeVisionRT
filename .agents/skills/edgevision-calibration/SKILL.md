---
name: edgevision-calibration
description: J02 相机内参、桌面单应、移机复核或标记 PnP。
---

# J02 相机与平面定位

- 在 `projects/edgevision/` 查 `tools/j02_calibrate.py` 的 `calibrate`、`fit_desk`、`locate` 和 `marker_pose`。公开回放先用数据集内参。
- 核对成像模式、对焦、裁剪、格长和角点顺序。明确原图与去畸变坐标、单应方向、轴及毫米单位，避免重复校正。
- 无打印机时用 [屏幕棋盘格](../../../projects/edgevision/templates/j02_capture.md)。屏幕固定，移动相机整体，停稳再取样。板载镜头随开发板一起移动。9×6 为内角点数量，物理格长以屏显实测为准。相机之间不得共用标定参数。
- 单应只用于有效区内的桌面接触点。离面、越界、移机或模式改变时退回像素并记录原因。用 `tools/j02_desk_check.py` 复核，步骤见 `docs/j02-desk-check.md`。
- 原机位四个独立检查点最大误差 3.16 mm。新机位需重验。另报留出重投影误差、平面误差 P95 和无效率。
- PnP 另核已知标记边长、坐标轴、多解与正深度。缺独立真值时只报投影残差。
- 运行 `python3 -B tests/test_j02_calibration.py`，需 NumPy 和带 ArUco 的 OpenCV。合成测试只验数学与拒绝路径。
