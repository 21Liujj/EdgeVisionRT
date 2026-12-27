---
name: edgevision-rgbd
description: J12 单目相对深度、公开 RGB-D、点云配准与 6DoF 位姿。
---

# J12 空间感知扩展

- 在 `projects/edgevision/` 读 `docs/aerial-robotics.md` 的 J12 路径与 `docs/aerial-manipulation.md`。当前为 P1 设计，尚无完整 RGB-D 验收。
- 优先取获准的 TUM RGB-D 短序列。记录深度单位、无效像素、彩深内外参、时间配对误差和遮挡。公开回放、设备实采与单目预测分开统计。
- 先用已知点检查反投影与重投影、正深度、轴向和往返。约定 T_A_B 把 B 系坐标变到 A 系，再比较体素降采样、RANSAC 平面和 ICP 残差。
- 物体位姿需独立物体真值。分列可见率、有效率、平移、旋转、对称歧义与失败样例。相机轨迹真值只评相机。
- 缺绝对尺度只报相对远近，缺深度或标定失效退回像素。J02 的 `tools/j02_calibrate.py` 仅在有效平面或已知尺度标记条件下单独验证。
