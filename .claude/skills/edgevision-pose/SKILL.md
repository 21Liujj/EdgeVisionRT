---
name: edgevision-pose
description: J03 人体姿态、手部 21 点、手腕补框与 One Euro 滤波。
---

# J03 人与手

- 在 `projects/edgevision/` 查 `tools/j03_pose.py` 的 YOLOv8n-Pose、手检测和 RTMPose-Hand。用 `tools/j03_eval.py` 评估公开 COCO-WholeBody，遵守非商用研究许可。
- 核对权重、输入方向、左右手、点序与原图回映。人体报 OKS AP。手部 PCK 用标注手框长边归一化，单列指尖、小手、遮挡和无有效点。
- 分开报告真值手框与端到端结果。手腕补框曾使召回从 15.4% 到 57.9%，仍有漏手和遮挡后换号。SimCC 分数不能独立判遮挡。
- 对照 `perception/edgevision_perception/one_euro.py` 前后静止抖动和动作滞后。缺失或时间断档时检查滤波重置。
- 运行 `python3 -B tests/test_j03_geometry.py` 验证几何与滤波，需 NumPy 和 OpenCV。跨板同源精度另见 `docs/aerial-cross-platform-ai.md`。
