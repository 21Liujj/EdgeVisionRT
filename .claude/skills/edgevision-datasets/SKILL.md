---
name: edgevision-datasets
description: 接入 J13 光轮智能 LeRobot、RoboReward/DROID，核对版本、轨迹分组与盲测导出。
---

# J13 公开数据接入

从 `projects/edgevision/` 进入。[数据表](../../../projects/edgevision/docs/j13-public.md)记录 revision、划分和许可。新数据保留来源、许可、原始摘要与派生关系。

- 双视角、动作和关节状态对齐看 `tools/j13_lerobot.py`。按 episode、相机、步号和时间戳联查。已验两段 774 与 677 步。仿真示范回放不代表已搭建 Isaac 或 MuJoCo。
- 任务片段看 `tools/j13_roboreward.py`、`tools/j13_expand.py`。先锁定源编号，再纳入同源换指令和截短片段。按源轨迹隔离调参与验证，避免同视频跨集合。
- 拆分主机评分表与板端匿名输入。检查视频、拼图、任务 ID 和时间轴绑定，标签、目录中的分数不得进入推理。当前 [DROID 子集](../../../projects/edgevision/docs/j13-droid28.md) 为 28 组、77 段、130 条，首轮 9 条另计。
- 最小检查用 `python3 -B tests/test_j13_lerobot.py` 或 `python3 -B tests/test_j13_roboreward.py`。全帧接入转 `edgevision-robot-flow`，计分转 `edgevision-task-eval`。

[J11 匿名拼图](../../../projects/edgevision/docs/j11-host.md)用 tools/j11_host.py prepare 和 audit 固定 77 个视频。向推理端只提供 blind 目录。清单摘要与历史不符时单列结果。
