# J06 · F407 IMU 记录复算

2026-12-30 · [新实板与重开](j06-reopen.md)在 Jetson 复算 300 秒日志用时 5.384 秒，子进程最大 RSS 21,536 KiB，含启动、计算、摘要与输出。对 12 月 27 日原档复算，生产者位 23,611/23,611，量程已知 23,607 条，时钟估计 23,081 条，饱和 3 条，单独因 KnownBias 被拒 23,604 条。新旧日志没有合并。

串口收到完整帧、MCU 报告读取成功、主机允许使用样本是三项不同的指标。按[实板基线](j06-hardware.md)，12 月 27 日的两代共 23,611 条样本，缺号 0、饱和 3、主机 valid 为真 0 条。主机保留已知偏差标志。姿态精度和融合仍待独立验证。

## 对已结束的记录运行

在 `projects/edgevision` 下操作。输入为 [source-v2 探针](j06-clock-start.md)带 `--imu 1 --clock 1 --known-bias 1` 的完整 JSONL，包含原始接收块、解析帧、样本和最终汇总。脚本只读文件，不打开端口。以下示例复查历史实板日志，换轮时替换 `log` 并新建输出目录。

```bash
set -eu
umask 077
q="$HOME/edgevision-evidence/perception/J06"
log="$q/J06-hw-20261227-R9zDLT/board02.jsonl"
out=$(mktemp -d "$q/imu-check-XXXXXXXX")
echo "$out"
python3 -B tests/test_j06_serial.py
python3 -B tests/test_j06_imu_report.py
python3 -B tools/j06_imu_report.py "$log" --known-bias 1 --out "$out/imu.json"
```

工具先调用 [串口审计](../tools/j06_serial.py)复验原始字节、帧、握手、会话和 TIME 配对，再把同一次读取中发布的 SENSOR_INFO 和 IMU 对回帧。报告保留输入与源码 SHA-256。已存在的输出文件拒绝覆盖。审计异常时保留原日志和标准错误，分清采集不完整、协议错误及报告不一致。命令成功只表明记录自洽，仍要看以下分母。

| 字段 | 判读 |
|---|---|
| `wire_imu`、`imu_samples`、`unpublished_wire_imu` | 解码成功帧数、观察器发布数、两者之差。未发布帧要另外查看会话归属和重复序号。坏 CRC 等见 `parser_errors`。 |
| `producer_valid_samples`、`valid_samples` | 对已发布样本，前者只数线上 bit 0 置位次数，后者按主机质量位复验。主机规则仅忽略 Uncalibrated 和 IndexGap 两位。 |
| `known_bias_samples`、`blocked_by_bias_alone_samples` | 前者计入全部带 KnownBias 的样本，后者只计主机拒用原因唯一为 KnownBias 的样本。显式传 `--known-bias 1` 可发现整轮误关该策略，省略时仅检查一致性。此位来自主机配置，不能由此反推零偏数值。 |
| `clipped_samples`、`clipped_axes`、`raw_axis_counts` | 任意轴达到 −32768 或 32767 时每条样本只记一次，各轴另计。每轴的最小值、最大值、均值覆盖本代所有已发布样本，含饱和和无效样本。未知姿态下均值不能当作标定值。 |
| `sample_index_gaps`、`max_missing_run`、`index_wraps` | 按代内相邻样本的 uint32 差值累计缺失条数、最长一次缺失条数及回绕次数。重复、倒序和半范围歧义会报错。首尾未观测区间不纳入。 |
| `scale_known_samples`、`metadata_conflict` | 按量程复算原生坐标系的标称 m/s² 与 rad/s，检查元数据、时间戳类型和 DRDY。元数据缺失、冲突或不支持时不得发布 SI 数值。没有应用零偏修正。 |
| `sensor_interval`、`host_rx_interval` | 分别在传感器和主机各自时钟内相减。每代 n 条样本最多 n−1 个间隔，缺号时仍保留实际间隔。 |
| `clock_estimated_samples`、`host_rx_minus_estimate` | 本代最近 8 个已接受 TIME 对中，至少 3 个还在 3 秒窗口内，选调整后 RTT 最小的一对，相同取最近。复算主机接收时刻减估计采样时刻，保留负差计数。分位按最近秩取微秒，不能据此验收绝对同步精度或光学时延。 |

## 2026-12-30 · Windows 离线检查

工作树基线 `ce2c709`，Python 3.11.9 x64。对照锁定的 `src/io/imu_stream.cc`、`src/io/clock_association.cc`、`src/edge_protocol.c` 和探针源码，未改动固件或在线配置。串口测试 18/18、[IMU 测试](../tests/test_j06_imu_report.py) 15/15。另读历史 Linux PTY 文件 `probe-sim01.jsonl`，SHA-256 为 `80c7d68fb7b1de17c4dd81dd077620201ef22264b761fa860d8ad799b99b9d9f`。三代共 5 帧，发布 5 条，线上 bit 0 置位 5 条，主机 valid 为真 0 条，唯一拒用原因为 KnownBias 的有 5 条。时间估计 1 条，缺号、饱和、未发布均为 0。模拟输入包含故意注入的解析错误，不能替代实板结果。

| 检查 | 原串口 `audit(log)` | [扩展复算](../tools/j06_imu_report.py) `report(log, 1)` |
|---|---:|---:|
| 固定夹具单字段异常被拒绝 | 0/10 | 10/10 |
| 18,571 字节 PTY 文件每次复算时间 | 3.153 ms | 8.004 ms |
| 单次 Python 分配峰值 | 34.4 KiB | 133.1 KiB |

负例每次重新生成 `test_j06_imu_report.trace()`，只改最后一条样本。前八项取自 `test_wire_must_match_derived_fields`，另两项为加速度改为 `[0,0,1]`、角速度改为 `null`。原串口检查覆盖会话和计数，扩展检查进一步发现原始轴、有效位或单位换算被改写。此处的 10 项为构造样例，不能外推现场检出率。

计时使用 `perf_counter_ns`，两版各预热一次，再交替先后顺序共 20 轮，每轮各执行 10 次，取每轮单次均值的中位数。包含读文件，扩展版还含两次日志摘要和源码摘要，不含解释器启动与结果写盘。单独用 `tracemalloc` 测一次分配峰值，未测进程 RSS 和功耗。扩展版只在采集结束后运行，间隔和时间差的分位统计随样本量占用内存，以上代价仅适用于该小文件。回退时沿用原 `j06_serial.py audit` 即可。
