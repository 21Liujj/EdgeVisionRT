# J06 · Modbus RTU 只读台架自测

[工具](../tools/j06_modbus.py) 在 Linux 上用 `os.openpty()` 建立一对私有伪终端。客户端从一端发出固定的读请求，另一端由独立线程模拟传感器。命令行不接受设备路径。客户端没有写寄存器接口，模拟端也拒绝与固定请求不一致的字节串。

## 复现

在 `projects/edgevision` 目录运行。仅依赖 Python 3 标准库，输出必须使用新目录。

```bash
python3 -B tests/test_j06_modbus.py
python3 -B tools/j06_modbus.py selftest --out /tmp/edgevision-modbus-run01
```

Windows 可运行[单测](../tests/test_j06_modbus.py)中的协议和内存队列测试，Linux PTY 集成用例将跳过。队列测试不会出具 PTY 验收报告。Linux 自测预期生成 `report.json` 和 `events.jsonl`，退出码为 0，报告中 `mode=PTY_SIMULATION`、`status=PASS`、`transactions=14`、`valid=4`、`invalid=10`、`pty_epochs=2`。PASS 表示预设故障均被正确识别。

## 台架约定

站号固定为 1，功能码 04 读取输入寄存器，起始偏移 0、数量 3。各寄存器为高字节在前的无符号 16 位数。CRC-16/MODBUS 初值为 `0xffff`，右移多项式为 `0xa001`，发送低字节在前。寄存器用途仅供这个模拟台架，不能推断真实设备的地址表。

| 偏移 | 日志字段 | 含义 |
|---|---|---|
| 0 | `presence` | 0 未检测到，1 检测到。无效事务一律为 null |
| 1 | `sample_counter` | 采样序号，按 65536 取模 |
| 2 | `fault_code` | 0 正常，非零表示传感器故障 |

固定请求为 `01 04 00 00 00 03 b0 0b`。首笔正常响应 `01 04 06 00 01 ff fe 00 00 0c b7` 对应检测到物体、序号 65534、无故障。异常响应 `01 84 02 c2 c1` 对应 `exception_code=2`。检测到物体的信号来自模拟传感器，不能替代视觉证据或证明任务完成。

仅用上一次有效序号判断新鲜度。差值按模 65536 计算，0 表示重复，1 至 32767 表示前进，32768 至 65535 视为旧数据。错误事务不推进参考序号。传感器故障或新鲜度错误仍保留可信的计数和故障码便于排查。无法合法解析的值均为 null。

| 事务 | 场景 | 预期 `reason` |
|---|---|---|
| 1 | 正常帧分三次写入 | OK |
| 2–5 | CRC 错、错站号、错功能码、错误字节数 | BAD_CRC、WRONG_UNIT、WRONG_FUNCTION、BAD_LENGTH |
| 6–7 | 设备异常、在位寄存器越界 | EXCEPTION、BAD_PRESENCE |
| 8–9 | 序号 65535 → 0 | OK、OK |
| 10–12 | 重复、迟到旧序号、故障码 9 | DUPLICATE_COUNTER、OLD_COUNTER、SENSOR_FAULT |
| 13 | 150 ms 接收期限到达后才允许模拟端发回序号 2 | TIMEOUT |
| 14 | 新 PTY 从序号 3 恢复，沿用最后有效序号 0 作为参考 | OK |

## 如何读日志

`events.jsonl` 每行一笔事务。按 `tx_id` 排序，用 `pty_epoch` 识别通道。请求、期限内收到的应答、隔离的迟到包分别为 `request_hex`、`response_hex`、`late_hex`。无字节以空字符串表示。`rx_chunks` 保存客户端分段读取值，拼接后应等于 `response_hex`。报告的 `events_sha256` 对应完整日志原始字节。

`start_ns` 和 `end_ns` 是主机单调时钟，从开始发请求计到客户端接收完成或超时，隔离迟到包的耗时另计在整轮运行中。时间包含调度与 PTY 开销，不能解释为物理 RS-485 时延。数据消费方须先检查 `valid`，拒绝将 null 转成 0 或使用上一次的在位状态。

RTU 没有事务号。第 13 笔超时后，在旧端点读取并隔离迟到帧 `010406000000020000c153`，关闭两端，再创建新 PTY 执行第 14 笔。该方法验证软件隔离路径，无法证明真实总线的残留数据已经排空。本工具不验证收发器方向切换、终端电阻、波特率、物理字符间隔、长线抗干扰或真实传感器行为。
