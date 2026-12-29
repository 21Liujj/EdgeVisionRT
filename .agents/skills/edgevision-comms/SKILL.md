---
name: edgevision-comms
description: J06 STM32F407 串口协议、复位重握手、时间映射与 LED 光学回执。
---

# J06 串口与对时

以下路径和命令相对 `projects/edgevision/`。

- 帧格式查 `tools/j06_protocol.py`，审计查 `tools/j06_serial.py`，Linux 模拟端查 `tools/j06_pty.py`。
- 离线先跑 `python3 -B tests/test_j06_serial.py`。日志复算用 `python3 -B tools/j06_serial.py audit --log "$LOG" --out "$NEW"`。
- wire v1 小端，核对长度、CRC、粘包、截断、重复和回绕。无 boot_id，按 HELLO 换代、session 与请求编号配对。
- 重连即丢弃旧时钟，至少三组新 TIME 对后再核验映射。报告缺配数、往返分位和首次有效关联，分开主机与 MCU 时钟。
- `docs/j06-hardware.md` 实板 238/239 配对，一次复位从新 HELLO 到有效关联 2,095 ms。IMU 偏差和拔插待验。
- `tools/j06_clock_start.patch` 作用于外部主机探针。按 `docs/j06-clock-start.md` 核对版本，PTY 仅测首个 t1 到第三个 t4。
- 接板前核对板型、电平、串口归属、RTS/DTR、固件备份与构建。光学实验单刺激在途，硬件计时器量 LED 切换至视觉变化后完整回执，单列漏回和旧回执。
- CAN 与 Modbus 查 `edgevision-industrial-bus`，屏幕同步查 `edgevision-display`。

[12 月 29 日板端任务](../../../projects/edgevision/docs/prompts/J06_2026-12-29_home.md)包含已核对的探针与设备路径。运行 `bash tools/j06_offline.sh` 不打开物理串口。对真实日志用 `tools/j06_clock_report.py` 分代计算 HELLO 至首次关联和首个 t1 至第三个 t4，先跑 `tests/test_j06_clock_report.py`。每轮另核实设备、调制解调信号和人工复位时刻。

[重开实板对照](../../../projects/edgevision/docs/j06-reopen.md)用 `python3 -B tools/j06_reopen.py --verify evidence/2026-12-30/j06-reopen.json`。三轮对三轮测主机重新打开后的启动，区分首帧前噪声与会话内错误。按 [IMU 复算](../../../projects/edgevision/docs/j06-imu.md)用 `tools/j06_imu_report.py LOG --known-bias 1 --out NEW.json` 验证原生轴、量程、质量位、缺号与时钟估计。生产者成功位不能替代主机 valid。

[Linux PTY 故障实验](../../../projects/edgevision/docs/j06-pty-faults.md)只对新建伪终端运行。按原探针哈希、4 对以上和超时后的实测节拍复核，实际 USB 另验。[FreeRTOS 诊断目标](../../../projects/edgevision/docs/j06-freertos.md)在 firmware/f407_freertos，先运行 `python3 -B build.py --out NEW` 验证 DMA 模型及协议。实验版无 IMU，背光默认禁用，不能当作现用固件或向 FW 1.11 发送背光扩展。

[同口租约恢复与稳态](../../../projects/edgevision/docs/j06-holdover.md)用 `python3 -B tests/test_j06_holdover.py`、`python3 -B tools/j06_holdover_report.py --verify evidence/2026-12-30/j06-holdover-4.json` 复核。runner 主动让两次租约失效，仅限核实过的空闲实验板。旧探针只用于原始记录，跨代序号缺口单列。
