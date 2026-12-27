---
name: edgevision-timing
description: J01/J06/J09 帧龄、分位数、结果空窗、能量与跨设备对时。
---

# 时间与分母

以下路径相对 `projects/edgevision/`。先确定起止事件、时间源、单位、窗口，再选脚本。

- 主机耗时用单调钟。按会话、generation、frame_id 对齐，sequence 单独查缺口与回绕。分开标 DQ、提交、GPU 实际完成、后处理和发布，空检测也算完成。
- J01 查 `tools/j01_stats.py`。从 host_dq_ns 到 completed_mono_ns，含 GPU 完成与 NMS，未含曝光和发布。按完成时刻落入左闭右开窗口，默认首个完成后 10–90 秒取稳态。
- `docs/milestone-2026-12-27.md` 的 USB 短测稳态 P95 为 8.31 ms。引擎单流、CUDA 事件和相机结果各有起止点，重叠阶段不能直接相加。
- J09 查 `tools/j09_stream.py`。10 Hz 文件按 30 Hz 投递，完成帧龄从预定投递时刻算起。按时门槛为 33,333,333 纳秒。调度前微秒估计只作决策。
- 核对总输入等于队列淘汰、过期丢弃、迟到交付、按时交付之和。已交付帧算最近秩 P50/P95/P99，按时结果最长空窗含首尾。窗口无样本标未知，不填零。
- J09 能量查 `tools/j09_power.py`、`docs/j13-flow.md`。对模块输入功率按实际采样时刻积分，报告端点、采样间隔和覆盖阶段。分母为零时每成功任务能量无定义。
- J06 查 `tools/j06_serial.py` 和 `docs/j06-hardware.md`。复位后废弃旧时钟映射，每代至少三组新时间对再估计。主机往返、PTY 启动和实板复位分列，LED 光学回路待验。
- 按改动运行 `python3 -B tests/test_j01_tools.py`、`python3 -B tests/test_j06_serial.py` 或 `python3 -B tests/test_j09_power.py`。用原始行复算窗口和分母，分轮分位数的中位数不能代替合并分位数。
