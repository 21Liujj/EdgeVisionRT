---
name: edgevision-industrial-bus
description: 排查 J06 USB-CAN、SocketCAN/vcan、F407 心跳与 RS-485 Modbus RTU 到位信号。
---

# J06 工业总线

在 `projects/edgevision/` 先区分 [工位方案](../../../projects/edgevision/docs/j06-workcell.md) 的软件台架与实物。保留 USB 串口对时。外接 USB-CAN 方案无需拆 Jetson 机壳。

- `tools/j06_usbcan.py` 只读 sysfs。USB ID、gs_usb 绑定、实际接口名和物理收发是不同证据。勿假定 can0 为外接设备。`tools/j06_socketcan.py` 的 vcan 结果只计软件回环。
- `tools/j06_can.py` 与 `firmware/workcell/can_heartbeat.c` 对照 boot、序号、故障和失联。标准帧 0x181 仅用于独立测试台。`tools/j06_modbus.py` 和 `firmware/workcell/modbus_input.c` 只测固定读请求、CRC、超时和迟到响应。
- `tools/j06_workcell.py` 合并状态，信号无效或过期则停止依赖该设备的判断。已测 C 编解码、虚拟 CAN 和 PTY，不能推断 MCU 已烧录或物理总线已通。
- 离线跑 `python3 -B tests/test_j06_can.py` 和 `python3 -B tests/test_j06_modbus.py`。实机只用隔离台架，核对硬件手册、收发器、终端、速率、ACK、错误计数和复位恢复，勿在车辆或生产总线上测试。
