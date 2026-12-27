# J06 · USB-CAN 与 RS-485 工位验证

本项目采用外接 USB-CAN。Jetson 保持机壳完整，已有 USB 串口保留作对时、诊断和恢复观察。下图中的 CAN 和 RS-485 是实物接入计划。已经实测的物理通道只有 USB 串口，见[实板记录](j06-hardware.md)。

```text
USB 相机 ──> Jetson ────── USB 串口 / 对时 ────────────── 野火 F407 V2
               │                                              │
               └── USB-CAN ─── 经典 CAN / 设备心跳 ────────────┤
                                                              └── RS-485 / Modbus RTU ── 到位传感器
```

- Jetson 识别物体和手，核对区域与撤离证据。设备掉线时留存视觉结果，依赖设备的联合判断暂停。
- F407 计划以 100 ms 周期发送[提案中的心跳](j06-can.md)，包含状态、故障、序号、启动代次和毫秒计时。状态帧使用 11 位 ID `0x181`、DLC 8。这个 ID 只分配在独立台架上。
- F407 后续通过 [Modbus RTU](j06-modbus.md) 查询到位传感器。占位不能确定物品身份。当前 3 个输入寄存器为台架定义，实物接入应按传感器手册重新核对地址和量纲。读数上传协议仍待定义。
- [C99 协议模块](../firmware/workcell/README.md) 不含收发驱动、引脚配置或烧录镜像。当前 FW 1.11 的 USB 串口联调不能证明固件支持上述协议。

## 适配器怎么选

建议选一只预刷 [candleLight](https://github.com/candle-usb/candleLight_fw) 的 USB-CAN，带 CAN 收发器、CANH/CANL 端子和可切换的 120 Ω 终端电阻，支持经典 CAN 2.0。优先选有文档的隔离款。当前用不到 CAN FD。下单前让卖家确认下列信息。

> 这款插到 Linux 电脑后能用 SocketCAN 的 gs_usb 驱动吗？请提供 lsusb 的 VID:PID 和 ethtool -i 对应 CAN 接口的驱动名。出厂是 candleLight 固件吗？终端电阻是否可开关？

优先确认 `1d50:606f`，本次编译的模块也包含 `1209:2323`。两个 ID 来自 `modinfo` 的接口 0 别名。商品名、USB ID 都不能单独保证固件兼容。仅支持 SLCAN 或须专用 Windows DLL 的型号另需适配。Jetson 现有 `can0` 属于原生控制器，USB 适配器的接口号由系统分配。主板原生接口另需收发器，见 [NVIDIA Jetson Linux R36.4.3](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/HR/ControllerAreaNetworkCan.html)。

## 到货时按顺序做

1. 先不接 CAN 线。对照插入 USB 前后的 `python3 -B tools/j06_usbcan.py` 输出。脚本只读 sysfs，按 USB 父设备和驱动匹配，不打开 CAN 套接字。候选列表为空时检查 `lsusb`，工具只认识本次构建的两个 ID。
2. `USB_ID_ONLY` 说明只识别到候选设备，尚未证实驱动绑定。核对运行内核、驱动依赖、模块签名策略及适配器固件。模块加载需单独操作。出现 `GS_USB_BOUND` 后查看 `links` 中的实际接口及 `ip -details -statistics link show`，此时仍未证明收发。
3. 断电后对照[野火手册 §6.3.3](https://doc.embedfire.com/stm32_products/must_read/zh/latest/doc/introduction_of_stm32/STM32/ebf_stm32f407_batianhu_v1_v2/stm32f407_batianhu_v1_v2.html)和实物丝印检查收发器供电跳帽、板载终端电阻与适配器说明。F407 蓝色端子 CANH 对 CANH、CANL 对 CANL，使用双绞线，按两端说明处理信号参考地及隔离。勿接 485A/B、TTL、供电脚。按[适配器指南](https://canable.io/getting-started.html)核对总线两端各一只 120 Ω，已有终端时避免重复添加。
4. 在独立双节点台架上验证程序备份、F407 时钟与位时序，双方约定同一速率。建议起点 500 kbit/s。先看 F407 周期帧和接口错误计数，再测复位、失联与恢复。两节点只有一个发送端时，另一端需要能够产生 CAN ACK，纯监听模式无法提供 ACK。物理验收记录接口名、速率、原始帧、丢序、错误计数与恢复用时。不要在车辆或现场生产总线上运行台架实验。

## Jetson 构建记录

L4T 36.4.3，aarch64，`5.15.148-tegra`。本机 CAN_RAW、CAN_DEV、VCAN 可用，CONFIG_CAN_GS_USB、CONFIG_CAN_SLCAN、CONFIG_CAN_PEAK_USB 均未启用。基于 [Linux stable v5.15.148 的 gs_usb.c](https://github.com/gregkh/linux/blob/v5.15.148/drivers/net/can/usb/gs_usb.c) 和本机匹配的内核头、Module.symvers，在独立目录完成[外部模块构建](https://docs.kernel.org/kbuild/modules.html)。46 个模块符号的版本与头文件中的表相符。未安装或加载模块。内核升级后需重新核实版本和编译环境。

```bash
# 只适用本次内核，在空目录中准备上游文件 gs_usb.c 后执行
test "$(uname -r)" = 5.15.148-tegra || exit 1
echo 'd1ee028fd35e29f1c120577f62d1c3d670731b3b5104f4107278d061a7e5ac06  gs_usb.c' | sha256sum -c - || exit 1
printf 'obj-m += gs_usb.o\n' > Makefile
make -C /lib/modules/"$(uname -r)"/build M="$PWD" modules
modinfo ./gs_usb.ko
modprobe --show-modversions ./gs_usb.ko
```

## 一键复跑软件台架

从 `projects/edgevision` 运行。需要 GCC、Python 3、Linux PTY 及[隔离的 vcan 环境](j06-socketcan.md)。输出目录必须尚不存在。脚本不会操作真实 CAN、串口、GPIO 或 MCU Flash。

```bash
bash tools/j06_bench.sh --out "$HOME/edgevision-evidence/bench-$(date +%s)"
```

| 层次 | 验收方式 |
|---|---|
| 线格式 | C99 编解码测试，CAN 对照 Python 心跳，Modbus 请求和响应逐项比对。超时后迟到的合法字节只用作解析对照。 |
| Linux vcan | 两个套接字在隔离网络中传递 4 帧，含序号回绕。另有两次静默检查，状态依次为确认中、就绪、过期、离线、确认中、就绪。 |
| Linux PTY | 模拟 14 次事务，4 次可用，10 次按预期拒绝，包括 CRC 错误、重复、迟到和传感器故障。 |
| 联合判断 | 13 组合成场景。1 组确认、1 组未完成、1 组取消、10 组暂缓。报告为 `workcell.json`，`physical_bus=false`。 |

[联合判断代码](../tools/j06_workcell.py)在合成时钟上重排独立夹具。台架规则要求同一试次和启动代次，接收时间来自同一单调时钟，最大年龄 250 ms，三路最大时间差 100 ms。明确取消优先。节点须就绪，读数有效且无故障，视觉已完成且占位一致才能确认。8 位代次会回绕，实机还需引入完整会话标识和重连清空规则。以上阈值待实测，输出只用于审阅。未执行物理动作。
