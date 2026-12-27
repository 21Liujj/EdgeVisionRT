---
name: edgevision-roi
description: J03–J04 旋转裁剪、镜像、补边与原图坐标回映。
---

# J03–J04 ROI 几何

- 在 `projects/edgevision/` 读 `perception/edgevision_perception/roi.py`，再查 `tools/j03_pose.py` 的 `hand_keypoints` 与 `transform_checks`。
- `Roi.from_box` 接收原图 xyxy，先匹配输出宽高比再扩边。旋转符号沿用 OpenCV，水平镜像在旋转后进行。中心映射到 (W/2, H/2)。
- 每帧保留裁剪矩阵、镜像与有效区域。点用 `to_crop` 和 `to_source` 往返。校正、letterbox 和实例掩膜按各自变换逆序还原。
- 运行 `python3 -B tests/test_j03_geometry.py`，需 NumPy 和 OpenCV。检查中心、旋转、镜像、空框和实际裁剪像素。修改采样时加测奇数补边、半像素及越界。
- 几何往返只验证坐标。换后端需另比原图点误差与任务误选率。复用时绑定会话、实例及有效期，身份变化或过期后重新检测。
