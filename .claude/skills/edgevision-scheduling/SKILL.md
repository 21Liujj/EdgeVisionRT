---
name: edgevision-scheduling
description: 分析 J09 逐帧、固定间隔、光流与负载调度，复算帧龄、按时交付和感知能耗。
---

# J09 轻量感知调度

在 `projects/edgevision/` 区分两条实验。离线全帧比较任务质量，定频回放看时限和积压。板端 Agent 扩展已暂停，仅按需读取已有证据。

- [五组对照](../../../projects/edgevision/docs/j09-scheduling.md) 用 B0 逐帧、B1 每三帧检测、B2 稳定目标光流、O1 设备负载、O2 任务预选档。固定输入、检测器和评分器，单列调用数、共同作答误差、完成召回及按时正确数量。
- `src/j09_scheduler.cc` 只做有界决策。`tools/j09_dispatch.py` 读 CPU、GPU、温度、可用内存、队列和帧龄。未知负载不能视作空闲。断帧清跟踪；失配、越界或突变回检测。只有推理线程持有 TensorRT 上下文。
- `tools/j09_matrix.py` 全量不丢帧，`tools/j09_stream.py` 用投递时刻计算帧龄。核对输入总数等于队列淘汰、主动丢弃、迟到与按时之和。报告最长无按时结果间隔。人工停顿、源帧率和回放帧率需分别说明。
- `tools/j09_power.py` 积分 VDD_IN，只对齐同窗口能量。`tools/j09_outcomes.py` 复算匿名任务结果。预规划、检测、复核耗时分列。
- CPU 可离线跑 `python3 -B tests/test_j09_adaptive.py` 或已构建目录中的 `ctest -R '^j09_scheduler$' --output-on-failure`。不用启动设备服务。
