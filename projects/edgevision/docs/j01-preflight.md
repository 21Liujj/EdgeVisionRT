# J01 · USB 实时预检的离线复核

[采集入口](../tools/j01_usb_run.sh)结束后，在 `projects/edgevision` 下运行以下命令。输入为整轮目录，内含 `exit_code`、`tegrastats.log` 及 `probe/` 下的 `summary.json`、`detections.jsonl`、`events.jsonl` 和 `health.csv`。保留 `context.txt` 可额外核对退出后仍占用相机的警告。复核过程不打开相机，不加载模型。

```bash
python3 -B tests/test_j01_preflight.py
python3 -B tools/j01_preflight.py --run "$D/camera" --seconds 1800 --out "$D/camera-preflight.json"
```

每轮输出文件必须是新文件。输入在复算前后分别计算 SHA-256。报告只保留数值、预设状态、类别固定的错误码和摘要，剔除设备路径、标签、框坐标、原始错误内容与绝对时间。原始文件留在设备。复算脚本和基础统计脚本的摘要见 `source_sha256`，实际采集二进制和模型的版本仍需结合原始运行记录核对。

## 时间和分母

- [原有统计](../tools/j01_stats.py)按完成时刻归窗。帧龄为同一主机单调钟的 `completed_mono_ns − host_dq_ns`，包含 GPU 完成和 NMS，不含曝光及随后发布。默认截止期为 1000/30 ms。空检测也算有效完成。
- [预检工具](../tools/j01_preflight.py)分别保留启动至末次完成的 `full_until_last_result` 和首个完成后第 10 秒至第 1800 秒的 `steady`。分钟表 `minutes` 从首个完成开始，每分钟左闭右开，含预热。每行给出实际完成数、分位、超期数、空检测数以及包含分钟边界的空窗。最后不足一分钟按计划剩余秒数计。各分钟完成数之和加 `after_budget` 必须等于全程发布行数。采集丢帧只能按原始计数所在范围报告，不能从每分钟的发布行数反推。
- `longest_adjacent_result_gap_ms` 跨分钟比较相邻完成时刻，`last_result_to_stop_ms` 单列末次完成至请求停止的尾部空窗。`longest_gap_including_start_stop_ms` 还包含冷启动和尾部。任何一项都不能单独证明物理断线恢复。
- `counter_residuals` 核对出队帧、复制、READY 淘汰、关闭丢弃、提交前丢弃、完成和发布是否逐层守恒。终态池占用应为零。探针的 `empty_results` 覆盖所有已完成推理，包括可能在停止时被丢弃的结果，故已发布空检测数与其差值应落在 0 至 `stale_or_stopped_results`。驱动层 `sequence_gaps` 和已发布结果之间的序号缺口分开报告。
- [探针](../tools/capture_inference_probe.cpp)最终采集与队列计数来自末次后端快照，推理计数跨整轮累计。若发布记录跨代，报告标记 `MULTIPLE_GENERATIONS_COUNTER_SCOPE`，保留恢复状态进入次数并拒绝把不同范围的计数当作同一代的验收分母。

## 温度、功率与内存

`health` 按单调钟统计健康采样数和含首尾的最长空窗。外部 tegrastats 只有秒级墙钟，`telemetry.wall_minutes` 从其自身首条时间戳重新分分钟，与相机分钟表独立。每个指标单独给出有效样本数、均值和最大值。核对 `timestamped`、`span_s`、`missing_seconds`、`duplicate_seconds`、`max_spacing_s` 与温度、功率同时可读的行数后，再解释结果。墙钟回退时不进行时间分桶。VDD_IN 取瞬时 mW 列，不作精确能量积分。

`telemetry.system_memory` 给出整机 RAM、交换区首尾样本和首末各 60 秒均值之差。少于 120 秒时两个窗口可能重叠。该变化同时受文件缓存和其他进程影响，不能据此认定进程内存泄漏。

## 失败与验证范围

`FAILED` 返回非零，检查缺失输入、进程退出码、INTERRUPTED、提前停止、模型或采集错误、未释放资源、重复结果、空分钟、遥测缺失和计数残差。局部遥测缺口或观察到恢复状态时检查 `COMPLETE_WITH_WARNINGS`。需要逐行定位时按 [j01_stats.py](../tools/j01_stats.py) 的 CLI 对设备上的原始日志复算，输出保留在设备。

2026-12-30 在 Windows 运行 [专项测试](../tests/test_j01_preflight.py) 11/11、基础工具测试 10/10。另以构造的 1,800 秒、30 Hz 数据运行 CLI，54,000 行分为 30 个各 1,800 条的窗口，稳态分母 53,700，健康行 7,204，遥测行 1,801。该夹具为合成验证。相机在线结果必须以实际运行汇总为准。该链路的预检不覆盖完整 J14 栈、物理故障注入或更长时段的正式长稳。

## 2026-12-30 · Jetson 实时 USB 预检

[逐分钟脱敏结果](../evidence/2026-12-30/j01-preflight.json)为 COMPLETE_WITH_WARNINGS。原始目录 `J06/home-hw-dyzp2dYT/camera`。设备按稳定路径与占用复核。复用 12 月 27 日 J01 的探针、YOLOv8n 模型、FP16 引擎、标签、两份共享库，6 个文件摘要相符。YUYV 640×360、30 Hz、4 个驱动缓冲、CUDA 融合预处理、单路同步推理。无第二个摄像头拥有者，未改服务。期间有 SSH、短时 CPU 和 PTY 复算，无其他实验 GPU 任务。用 `bash tools/j01_usb_run.sh "$PROBE" "$DEV" "$MODEL" "$LABELS" "$NEW" 1800` 启动，外层墙钟 01:09:55–01:40:02（UTC+8），探针从启动至首结果 2.500 s，首结果至请求停止 1,800.000491 s，正常退出 0。

|指标|实测|
|---|---|
|采集和结果|DQ 54,073，READY 淘汰 62，发布 54,011，其中空检测 51,043。驱动序号缺口、坏帧、池满、过期提交、最终忙槽均 0。采集超时 1，未触发恢复状态，代次 1|
|整轮|30 个分钟窗，首分钟 2 条超过 33.33 ms，最长帧龄 65.319 ms。最长相邻结果间隔 38.879 ms。含冷启动最大空窗 2,499.803 ms|
|首结果后 10–1800 s|53,709 次，30.005 次/秒。DQ 至推理完成 P50/P95/P99 为 8.084/8.206/8.310 ms，超时限 0。历史 80 秒稳态 P95 8.31 ms，未控制场景和时长，不归因为优化|
|遥测|1,793 行均有功率和温度，跨度 1,801 秒，9 个墙钟秒没有采样，最大间隔 2 秒。VDD_IN 样本均值 7.768 W、最高 8.978 W，最高结温 57.531 °C|
|资源|系统 RAM 首尾 60 秒均值 3,057.133 → 3,233.767 MB，交换区 864.75 → 831 MB。没有单进程泄漏结论，停止耗时 10.689 ms|

这轮只验相机到目标检测结果。预检退出后设备无占用。没有注入物理断连，不能由零恢复次数推出恢复成功。未冻结 J14 全栈，不计 2 小时或 12 小时验收。
