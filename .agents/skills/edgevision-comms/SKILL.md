---
name: edgevision-comms
description: J06 F407 定时器、UART DMA、FreeRTOS 与光学回执。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J06 F407 定时器、UART DMA、FreeRTOS 与光学回执

[阶段入口](../../../projects/edgevision/docs/aerial-robot-comms.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

先确认板型、接口、电平、固件备份和可复现构建。开板前用伪终端验证协议版本、端序、长短包、CRC、粘包、截断和超时。

按 boot_id / seq 配对，硬件计时器记 LED 切换至完整回执。单个刺激在途，要求真实视觉变化。测试计数回绕、重复、复位、慢读与串口断连。

给总刺激、漏回、旧回执、抖动、任务水位和外部响应分布。保留仿真与硬件分表，IMU 或 CAN 依设备加入。
