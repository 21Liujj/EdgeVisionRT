---
name: edgevision-track
description: J04–J05 实例关联、遮挡恢复、手物换号或 J13 轨迹核对。
---

# J04–J05 身份连续性

- 在 `projects/edgevision/` 对照 `perception/edgevision_perception/tracking.py` 的 `Tracker` 与同目录 `tracking_reid.py` 的 `RecoveringTracker`。半合成对照入口为 `tools/j04_tracking.py`。
- 检测、轨迹和事件 ID 分开。按类别、位置、时间和可用外观做一对一关联。记录门限、未配对代价、可见性与过期时间。切片或换代即重置。
- 同类交换、低分重复框、遮挡、离场重入分别测试。歧义保留未知并撤销事件提交资格，不能凭预测位置确认身份。
- 运行 `python3 -B tests/test_j04_instances.py`。独立列出 ID 切换、断轨、同 ID 恢复、错选与延迟。历史恢复 12/19 来自半合成数据。
- 公开机器人视频另查 `tools/j13_flow.py` 和 `docs/j13-flow.md`。其框关联仅在片内有效，逐帧模型输出不提供人工跟踪真值。
