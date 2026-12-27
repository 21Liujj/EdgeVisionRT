# J06 · Jetson 与野火 F407 V2 实板串口及复位测试

2026-12-27。板载 CH340 接 Jetson，原固件保留。测试目的为确认协议通信、硬件复位后的新会话与时间映射。现有 [PTY 测试](j06-serial.md)负责可控的错误注入，两类数据独立统计。

## 接线与环境

- 野火霸天虎 V2、4.3 英寸屏、原供电方式。板左侧标有「USB 转串口」的 Mini-USB 用一根数据线接 Jetson USB-A。默认连接 USART1，见[野火接口说明](https://doc.embedfire.com/stm32_products/must_read/zh/latest/doc/introduction_of_stm32/STM32/ebf_stm32f407_batianhu_v1_v2/stm32f407_batianhu_v1_v2.html)。[fireDAP](https://doc.embedfire.com/stm32_products/must_read/zh/latest/doc/quickstart/DAP/DAP.html)用于烧录与调试，本次未参与。
- Jetson Orin Nano，L4T 36.4.3，内核 `5.15.148-tegra`。本次 USB 路径 `1-2.3`，VID:PID `1a86:7523`，串口别名 `/dev/edgevision-mcu-j06` 指向 `ttyUSB0`。重新接线或重启后按设备实际路径复核，不能沿用旧设备编号。
- 系统未启用 CONFIG_USB_SERIAL_CH341。用旧工程已锁定的 [Linux 5.15.148 ch341.c](https://github.com/gregkh/linux/blob/v5.15.148/drivers/usb/serial/ch341.c) 和本机内核头临时编译并加载模块。仅为上述 USB 口设置运行期规则，停止此次误认 CH340 的 BRLTTY 实例。未禁用系统服务，未安装启动项。重启后模块和规则需重新核对。参见[问题记录](debugging_journal.md#ev-j06-001)。
- 主机端沿用 11 月 J12 归档 `source-v2/build/host/mcu_bridge_probe`，115200 波特。参数 `--duration-ms 300000 --deassert-modem 1 --imu 1 --clock 1 --known-bias 1`。每次打开检查 RTS/DTR 解除后的读回值，避免 [ISP 控制信号](https://doc.embedfire.com/mcu/stm32/f407batianhu/std/zh/latest/book/ISP_download.html)干扰启动。未修改 BOOT、跳帽和 Flash。

## 结果与边界

| 检查 | 结果 |
|---|---|
| 首次尝试 | 打开成功，9.5 秒内没有收到有效帧，保留失败日志。第二次打开后用户按 RESET，才收到 HELLO。 |
| 正式记录 | 主机探针运行 300.007 秒，含最初等待人工复位约 62 秒。串口打开一次，两次握手。收到 24,091 帧，无解析错误。HELLO 两次均为 FW 1.11、能力值 5，历史记录的能力值 7 不作本次结论。 |
| 往返 | 239 次请求中 238 次配对，主机发送排队到收到完整应答 P50 / P95 / P99 为 9.476 / 13.844 / 14.843 ms。第 127 次在新 HELLO 前 116 ms 发出，旧会话结束前无配对，单独计数。 |
| 运行中短按 RESET | 第一代和第二代从收到 HELLO 到握手完成分别 7 ms 和 8 ms。第二次在探针第 188734 ms 收到 HELLO，188742 ms 建立新会话，188824 ms 时钟仍无效，190829 ms 首次观察到有效。两代均在 3 组新时间对后才出现样本时间估计。未测量按键到 HELLO 的时间。 |
| IMU | 两代分别 12,506 与 11,105 条，各自从序号 0 开始，代内无序号缺口，无跨会话归属错误。已知偏差策略下 23,611 条的 valid 均为 false，3 条出现饱和。未验收姿态融合。 |
| 未覆盖 | USB 物理拔插、MCU 记录 LED 切换及收到视觉回执的同钟耗时、CAN/RS-485 实总线、长稳。 |

## 2026-12-27 · 主机启动对时补丁的独立 PTY 复测

Jetson 上用同一 Linux 探针交错运行 AB、BA、AB，每组 3 次。每次接受 5 个 TIME 对，均无超时。末代首个 `t1` 到第三个 `t4` 的组内中位数从默认间隔的 2,022.855 ms 降至缩短前两个间隔后的 417.558 ms。见[逐轮数据与构建哈希](j06-clock-start.md)和[汇总](../evidence/2026-12-27/clock-pty.json)。

这次 PTY 没有物理复位 F407。上表实板运行中复位从新 HELLO 到首次观察到时钟关联为 2,095 ms，仅测到 1 次。两项计时起止点不同，补丁的实板收益尚待验证。

## 独立复算

Jetson 上的运行目录在 `~/edgevision-evidence/perception/J06/J06-hw-20261227-R9zDLT`。保留失败的 `board01.jsonl` 以及正式的 `board02.jsonl`、`audit02/report.json`、`verify-v2/board-audit/report.json`。以下命令在感知项目目录或本次 `verify-v2` 目录执行，只读日志，不打开串口。

```bash
run="$HOME/edgevision-evidence/perception/J06/J06-hw-20261227-R9zDLT"
sha256sum "$run/board02.jsonl"
out=$(mktemp -d "$run/recheck-XXXXXX")
python3 -B tests/test_j06_serial.py -v
python3 -B tools/j06_serial.py audit --log "$run/board02.jsonl" --out "$out/audit"
```

原始日志 SHA-256 为 `e2c00c22d5cf7cdb723155f07f7bb0e037978d0db64596b7cc76fddb46c5e54d`。原生探针 SHA-256 为 `9acb972a7d0f224b2186499257d62215dd051cd39714eff730ce6863d6581058`。查看 `sessions`、`unaccepted_requests`、`host_roundtrip` 三项。审核会拒绝跨会话 IMU 样本，以及未收齐三组新时间对却发布估计时刻的日志。通过仅代表记录自洽，不证明传感器精度。
