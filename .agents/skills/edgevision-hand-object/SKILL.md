---
name: edgevision-hand-object
description: J05 手物事件、撤手证据与 J11 任务完成判定。
---

# J05 交互到 J11 判断

- 在 `projects/edgevision/` 从 `tools/j05_pipeline.py` 查逐帧输入，`perception/edgevision_perception/interaction.py` 管理交互，`tools/j05_clearance.py` 核实撤手，`tools/j11_task.py` 判任务。
- 绑定会话、代次、手 ID、目标 ID、证据帧和起止时间。分别标注接近、抓取候选、移动、放置和撤手。二维相交不能证明拿起。
- 目标冲突、换号、失效或取消要撤销旧候选。`UNKNOWN` 或 `CANCELLED` 后等手离开所有物体再开段，隐藏轨迹也不能证明离开。
- 运行 `python3 -B tests/test_j05_clearance.py` 和 `python3 -B tests/test_j11_task.py`。按任务分别报误报完成、漏报、覆盖和拒绝原因。
- `docs/j05-real-replay.md` 的第 269 帧只有 PLACE 候选，原手撤离证据不足，任务保留 UNKNOWN。机器人回放需夹爪证据，勿套用人手关键点。
