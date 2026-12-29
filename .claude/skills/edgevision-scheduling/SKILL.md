---
name: edgevision-scheduling
description: J09 检测与传播调度、首现诊断、按需感知、原生前后处理和时限能耗复算。
---

# J09 轻量感知与调度

在 `projects/edgevision/` 按问题选入口。板端诊断 Agent 与策略扩展保持暂停，离线复算无需启动服务。

- [调度基线](../../../projects/edgevision/docs/j09-scheduling.md)用 B0 逐帧、B1 固定间隔、B2 光流、O1 负载、O2 预选档。`src/j09_scheduler.cc` 只做有界决策，`tools/j09_dispatch.py` 传负载、队列与帧龄。未知负载不当空闲。
- `tools/j09_matrix.py` 离线保留全帧，`tools/j09_stream.py` 定频回放从预定投递计帧龄。核对输入数等于队列淘汰、主动丢弃、迟到与按时之和。`tools/j09_power.py` 只积分同一窗口 VDD_IN，任务评分看 `tools/j09_outcomes.py`。
- [视觉对照](../../../projects/edgevision/docs/j09-vision.md)从 `tools/j09_visual.py` 和 `tools/j09_motion.py` 看 L 光流、G 弱响应门控、T 模板。逐片重置，断帧重检，传播失败在本帧重检。传播不增加检测命中，弱响应不生成框。
- `tools/j09_agreement.py` 用 B0 同类 IoU ≥ 0.5 一一匹配，首现排除片首。此项只测检测器一致性。`tools/j09_object_score.py` 用独立 RoboInter Primary 框评分，未标物体不判误报，服务时长不含排队。
- `tools/j09_ego.py` 给出相机运动与残差候选，`tools/j09_dock.py` 只报 ArUco 图像位置。合成回放不能证明避障、距离、位姿或实机对接。
- `tools/j09_specialists.py` 的 `Specialist.step` 按需跑姿态、手和分割。只用已有引擎，同一线程持有、按帧复用，换片调用 `reset()`，结束 `close()`。单项验证不能代替多任务调度实测。
- `tools/j09_pack.py` 和 `tools/j09_candidates.py` 调用 `src/j09_pack.cc`、`src/j09_candidates.cc`。按 U 原版、P 预处理、D 筛选、F 两者比较最终列表摘要，差异回退 U。不能据此声称原始张量或在线帧率一致。
- 离线复算用 `python3 -B tools/j09_verify_visual.py` 与 `python3 -B tools/j09_native_bench.py --verify evidence/2026-12-28/native`。仅核算存档时可用 `python3 -B tools/j09_verify_agreement.py evidence/2026-12-28/agreement`。
- 单测用 `python3 -B -m unittest discover -s tests -p 'test_j09_*.py'`。按模块选同名测试，如 `tests/test_j09_specialists.py`。原生差分需 C++17 或指定动态库，图像测试需 NumPy、OpenCV 和对应 ArUco 支持，单列跳过项。

调用 `tools/j09_board.py` 时每段建立一个 Scheduler，重置 Board。五个配置均包含深度，有有效配对才返回图。`tests/test_j12_map.py` 检查周期请求和 RGB 降级。

七项混合短测见 `tools/j09_mixed.py`。用 `--verify` 复算 `evidence/2026-12-28/visual/repeat-tum.json`。时延截止于逐项 publish 回调。分别统计缺测、超时和延后取样，不把内存回放写成在线采集。

RGB 源可显式通过 `board(..., mono_path=..., relative_period=6)` 启用低频相对逆深度。米制 `depth` 独立返回。对比逐帧与低频时分列统一 33.33 ms 时限、更新频率和最大间隔。

单目优先实验 `tools/j09_mixed.py --relative mono.engine --depth-trial` 保持周期，改变相同时限与周期内的顺序。仅在需要空间提示时选 `depth_first`。检查手与姿态的首周期代价，结果见 `docs/j12-rgbd.md`。

纯端侧为 P0，默认关闭[端边协同 P1](../../../projects/edgevision/docs/aerial-vlm.md#edge-option)。固定实时视觉留在板端。仅在纯端侧验收后另测局域网语义请求的排队、过期、断网回退和重连，分列冷启动和最长空窗。方案尚未上线，离线双端对照单独报告。

[人体与对接首周期权衡](../../../projects/edgevision/docs/j09-balance.md)限 mixed + relative=6。`tools/j09_mixed.py --balance-trial` 交错比较 depth_first 和 balanced，用 `tools/j09_balance.py` 聚合。首个周期、任务自身截止和有内容的输出分别统计。默认不变。
