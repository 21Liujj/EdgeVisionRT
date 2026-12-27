---
name: edgevision-manipulation
description: J13 公开机器人数据接入、盲评与示教回放，J15 实机执行边界。
---

# J13 公开数据主线与 J15 实机扩展

- 在 `projects/edgevision/` 先读 `docs/j13-public.md`、`docs/j13-flow.md`。J13 为 P0，优先公开数据，无需现场拍摄。核对许可、版本、原划分和文件哈希。
- 光轮智能 LeRobot 样例用 `tools/j13_lerobot.py` 检查双视角、动作和状态的时间、单位及缺失。不能把记录偏移当硬件延迟。
- RoboReward 验证集 DROID 子集按源轨迹隔离，区分改写、截短和真实失败。用 `tools/j13_flow.py` 生成片内轨迹，`tools/j13_resident.py` 盲推，`tools/j13_flow_score.py` 独立评分。真值不进推理端。
- 在固定任务上分开比较终帧、六帧和附加轨迹。在线前缀只用当时可见信息。报告共同作答 MAE、全量命中、拒答、完成召回与误报。
- 运行 `python3 -B evidence/2026-12-27/flow/verify.py` 复算摘录。28 组 130 条是开发诊断集，六帧完成召回 0/21。原始多视角、人工复核及独立留出仍待补。
- J15 为 P2，另核平台授权、手眼标定和实际反馈。禁止将进度分、回放或预测动作当成执行确认。
