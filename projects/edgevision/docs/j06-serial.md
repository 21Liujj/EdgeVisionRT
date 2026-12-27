# J06-C1 串口协议回放与离线核验

**2026-12-27 · Jetson Linux 伪终端仿真通过。** 这轮验证了原生主机探针遇到坏帧、重试和会话切换时的行为。对端由 Python 模拟，未连接实体 F407。板型、现有固件、串口归属与实物测试仍按 [J06 准入要求](aerial-robot-comms.md) 单独核验。

## 复跑

在 `projects/edgevision` 执行。单测和日志核验只依赖 Python 标准库。Linux 伪终端测试还需原工程编译的 `mcu_bridge_probe`，将环境变量 `PROBE` 指向其可执行文件。工具自动创建两对伪终端，不接收硬件端口参数。

```bash
python3 -B tests/test_j06_serial.py -v
base="$HOME/edgevision-evidence/perception/J06"
mkdir -p "$base"
run=$(mktemp -d "$base/J06-pty-XXXXXX")
python3 -B tools/j06_serial.py selftest --probe "${PROBE:?请设置原生探针路径}" --out "$run/sim"
python3 -B tools/j06_serial.py audit --log "$run/sim/probe.jsonl" --out "$run/audit"
```

`sim` 保留原始 `probe.jsonl` 和 `probe.stderr`。两个输出目录各有 `report.json`，含执行参数、源码与输入哈希、状态及退出码。复算旧日志时替换 `--log`，每次选新的 `--out`。旧版 `mcu_handshake_probe` 只有整帧日志，可查握手和 CRC，无法复原原始读块或计算 TIME 往返。

## 协议与计时

沿用 J12 `source-v2` 快照的 wire v1。该快照基于 `666a3a1`，另含未提交源码，按快照清单核对。原探针 `tools/mcu_bridge_probe.cc` 的 SHA256 为 `78bd0b9aa06cefabf90c5e9d238962ca211fbf9d8ef8db1c30e215f931cbb0ea`。

- 22 字节小端头含 `A5 5A`、版本、类型、长度、序号、会话和微秒时间戳。负载最多 256 字节。CRC-16/CCITT-FALSE 从版本算到负载末尾，结果小端存放。测试中保留原 `mock_mcu.py` 独立生成的五组字节向量。
- `HELLO → SET_SESSION → ACK` 完成握手。SET 序号为 0，会话非零，重发保持逐字节一致。ACK 负载中的类型、状态和被确认序号共同匹配。v1 没有 boot_id，收到新 HELLO 后隔离旧会话。单凭 HELLO 无法证明发生了物理复位。
- `TIME_REQUEST → TIME_RESPONSE` 按主机代次、会话和 request_id 配对。主机在请求入队前取 t1，收到完整响应进入回调时取 t4。报告的 `host_roundtrip` 为 t4−t1，包含主机排队。对端记录接收 t2、发送 t3。`adjusted_rtt` 为 (t4−t1)−(t3−t2)。按接受样本的最近秩报告微秒分位数，拒收、超时和分母另列。

## 本轮覆盖与边界

Jetson 首轮日志位于 `$base/J06-bridge-20261227-d35peO/sim01/pty/probe.jsonl`，SHA256 为 `80c7d68fb7b1de17c4dd81dd077620201ef22264b761fa860d8ad799b99b9d9f`。

独立回放核对了 26 帧接收、9 帧发送、3 次握手和 5/5 次 TIME 配对。CRC、版本、长度错误和残帧超时各注入 1 次，还覆盖了分片、粘包、错误序号、重复与旧会话 ACK。断开至重开耗时 253 ms，重开至新握手耗时 5 ms。

仿真主机往返 P50 为 5446 µs，P95 为 5459 µs。模拟端令 t2 与 t3 相等，两个往返指标在本轮数值相同。该结果包含探针分块发送与系统调度开销，不能外推到 USB 串口、板端 DMA、光学回路或真实时钟同步精度。

`audit` 从原始读块重新分帧，核对声明的帧、握手及接受的时间对。超时计数来自探针摘要。日志记录不到所有轮询时刻，接近 200 ms 残帧超时边界的差异要回查原始读块。核验通过只代表记录自洽，不能确认日志来源、硬件身份或传感器有效性。
