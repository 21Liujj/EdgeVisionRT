---
name: edgevision-display
description: 开发 J07 网页与 F407 LCD 同帧显示、DP 串口包或以太网缩略图，检查帧错配。
---

# J07 双端显示

从 `projects/edgevision/` 进入。[协议说明](../../../projects/edgevision/docs/j07-dual-display.md) 目前覆盖离线预览。实板 UART 对时、LCD 驱动、以太网接收与可见刷新分别验收。

- `tools/j06_display.py` 与 `firmware/workcell/display_packet.c` 对照 DP v1 的 30 字节小端包、CRC、有效位和原图框。串口传单目标元数据，CAN 用于心跳。
- 撤销模型填边后从同一原图坐标生成两端预览。按 generation 和 seq 匹配。无效帧清框，拒绝乱序、旧代次、越界和截断。测试值 320×240、480×272 不能代替实屏参数。
- 若接连续图像，先验证 PHY、链路与恢复，再测分条缓冲、丢条、跨帧和刷新龄。F407 方案为 10/100 Mbps。网线规格不能证明吞吐。保留独立对时通道。
- 最小验证用 `python3 -B tests/test_j06_display.py`。静态页面转 `edgevision-showcase`。实板验收还需记录接收、绘制、实际可见和串口干扰。

[独立 F407 目标](../../../projects/edgevision/docs/j06-freertos.md)包含可选的 PF9 背光控制，需确认实物和极性。默认不操作背光。FW 1.11 无此接口，不能用告警或串口电平代替。
