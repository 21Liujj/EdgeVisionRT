# J06 · F407 静态 FreeRTOS 与双向 DMA 诊断目标

2026-12-30，`j06-freertos-20261230-win64`。[独立工程](../firmware/f407_freertos/)已通过主机故障测试并链接 Cortex-M4F ELF。[实验汇总](../evidence/2026-12-30/j06-freertos.json)保存源码、依赖和各版 ELF 摘要。**未烧录、未访问设备、未改变当前屏幕状态。** 旧工程已有 FreeRTOS 和 DMA 实验记录，本次交付的目标让当前仓库可以独立复现传输层行为、检查静态内存和故障边界。

现用固件仍参照 [FW 1.11 实板记录](j06-hardware.md)。本目标只实现握手、对时以及可选背光扩展，HELLO 标识为实验版 0.1，能力位为 0。未移植 IMU、告警执行、LCD 内容渲染或触控。不能用它替换现有固件做 [IMU 验收](j06-imu.md)，不能用缺少 IMU 样本的会话验收完整主机探针。

## 隔离复现

在 `projects/edgevision/firmware/f407_freertos` 下运行 [build.py](../firmware/f407_freertos/build.py)。主机需 Python 3、GCC。加入 `--deps` 还需 Arm GNU 的 gcc、objcopy、size、nm。仅首次加 `--fetch` 时通过 Git 获取三个固定版本。每轮使用新的输出目录，保留失败输出。命令不含烧写步骤。

```bash
work=$(mktemp -d)
python3 -B build.py --out "$work/host"
python3 -B build.py --fetch --deps "$work/cache" --out "$work/default"
python3 -B build.py --deps "$work/cache" --out "$work/dark" --backlight active-low --start-dark
python3 -B build.py --deps "$work/cache" --out "$work/high" --backlight active-high
```

Windows PowerShell 下使用下列命令。Arm 工具链目录应在本次会话的 PATH 中，也可传入带完整路径的 `--prefix`，末尾保留 `arm-none-eabi-`。

```powershell
$work = Join-Path $env:TEMP ("j06-" + [Guid]::NewGuid().ToString('N'))
python -B build.py --out "$work/host"
python -B build.py --fetch --deps "$work/cache" --out "$work/default"
python -B build.py --deps "$work/cache" --out "$work/dark" --backlight active-low --start-dark
python -B build.py --deps "$work/cache" --out "$work/high" --backlight active-high
```

[依赖清单](../firmware/f407_freertos/deps.lock.json)固定 [FreeRTOS-Kernel V11.1.0](https://github.com/FreeRTOS/FreeRTOS-Kernel/tree/dbf70559b27d39c1fdb68dfb9a32140b6a6777a0)（MIT）、[CMSIS Core 5.9.0](https://github.com/ARM-software/CMSIS_5/tree/2b7495b8535bdcb306dac29b9ded4cfb679d7e5c) 及 [STM32F4 设备头 v2.6.10](https://github.com/STMicroelectronics/cmsis-device-f4/tree/5f41fb29d22773896c780052bf61e47fc924d524)（Apache-2.0）。首次获取检查标签所指提交，每次都按 SHA-256 核对 36 个文件，含许可证。只从已核验副本编译。第三方文件、ELF、map 与主机可执行文件留在工作区外。缓存损坏时停止构建，另选新目录重建。Windows 初次取依赖时发现自动换行导致摘要不符，现固定 LF 并锁定文件字节。干净缓存重新获取后默认版 ELF 摘要一致，伪造依赖退出 1。

## 任务、内存和失败处理

- [启动和向量表](../firmware/f407_freertos/startup.c)按独立复位入口设计，要求 HSI 16 MHz、AHB/APB 无分频。启动检查时钟源和分频，TIM2 每微秒计数，单一通信任务扩展 32 位回绕。该扩展依赖任务在一次计数器回绕内运行，调试长暂停需丢弃该轮结果。
- [FreeRTOS 配置](../firmware/f407_freertos/FreeRTOSConfig.h)关闭动态分配，任务栈和 TCB 全部静态预留。通信任务优先级 3、512 字，监测任务优先级 1、256 字，Idle 192 字，每字 4 B。开启栈溢出检查，断言失败或栈溢出时记录故障、停串口与 DMA。监测任务每秒将栈剩余水位及计数复制到 `ev_health` 供调试器观察。未测实板栈水位。
- [外设入口](../firmware/f407_freertos/app.c)使用 USART1 PA9/PA10 AF7、115200 8N1。DMA2 通道 4，Stream 2 环形接收，Stream 7 单次发送。NVIC 分组值 3，4 个抢占位，三个外设 IRQ 的逻辑优先级均为 6，满足内核调用阈值 5。SysTick 和 PendSV 为 15。中断记标志、计数并通知通信任务。任务每 1 ms 超时复查，覆盖不足半环的短包。
- [环形处理](../firmware/f407_freertos/link.c)将完成中断计数、待处理 TC 和 NDTR 合为模 2³² 字节位置。两次读 TC 状态不同或 NDTR 为 0 时重试。单次最多复制半环 512 B，拷贝前后各取快照，发现覆盖风险即丢弃。按 10 位每字节估算，半环填满约需 44.44 ms。两次取样间隔达到 40 ms 时保守失效，即便静默也可能重连，避免在多次回绕合并为一次中断时误收。
- 发送区固定 44 B，另有一个 ACK 缓存和四个 TIME 等待位。满时拒绝新请求并计数。只有 DMA 完成、流已停且 USART TC 置位后才释放发送区。发送超时 20 ms、UART 错误、DMA 错误或环形数据不可靠时，先停流再清会话、未完成回复和残帧，重启后重新发 HELLO。一秒内从第三次异常起每次休眠 100 ms。停流超过 1 ms 时进入故障停机，禁止复用可能仍被访问的缓冲。
- [协议状态机](../firmware/f407_freertos/link.c)按 wire v1 解析小端帧。重复 SET_SESSION 回送原 ACK，租约内拒绝其他会话。TIME_REQUEST 必须来自当前会话并满足序号前进规则。t2 取拷贝完成后的任务处理时刻，t3 取回复准备时刻，未测到物理线路边沿。残帧 200 ms 后清除，租约 3 秒后重新握手，未知消息不续租。

## 可选背光

旧工程 F10 交接 `DONOR_SPEC.md` 指出连接器背光对应 PF9。[野火霸天虎 LCD 指南](https://doc.embedfire.com/mcu/stm32/f407batianhu/hal/zh/latest/doc/chapter26/chapter26.html)的 4.3 英寸 NT35510 示例中，背光由独立引脚控制，低电平点亮。手头模组的极性尚无本轮实测，**默认构建不包含 PF9 驱动**。选用 `--backlight active-low` 或 `active-high` 时才链接驱动。仅传 `--start-dark` 退出 2。两个参数同时指定时在启动阶段预装熄灭电平，再切换 PF9 为推挽输出。单独选极性时等到有效命令才操作 PF9。背光控制不切断屏幕供电。

实验版私有类型 `0x40` 仅用于隔离台架。载荷一字节，0 关、1 开。必须已发完当前 SET_SESSION 的 ACK，且通过 CRC、会话、租约和与 TIME 共用的递增序号检查。收到合法命令后准备 ACK，载荷为类型、状态 0、原序号，发送前通过 DMA 状态检查再写电平。重复序号、跨会话、非法值和 SET_ALERT 不得触发背光。串口重连保持最后电平。ACK 仅表示执行了软件路径，不能证明光学响应。现用 FW 1.11 未接入该命令，不向现板发送。

## 基线、结果和代价

MSYS2 GCC 15.2.0 主机执行 [C 故障夹具](../firmware/f407_freertos/test.c) 和 [Python 互操作测试](../firmware/f407_freertos/interop.py)。Arm GNU 14.2.1 使用 `-Os` 链接。以下为合成输入和静态链接结果。

| 测项 | 基线 | 当前结果与收益 |
|---|---|---|
| 生产者整整领先一环 | 只看 NDTR 取模的对照算法在 1,024 个起始偏移均误判为空 | 含圈数的位置比较拒绝 1,024/1,024，避免把覆盖后的旧字节当新数据。该简化基线仅用于构造反例，不能代表旧固件。 |
| 协议输入 | 24 B SET 与 28 B TIME 的每一位独立翻转 | 416/416 拒绝，恢复后下一次有效 TIME 有回复。27/27 个 TIME 字节切分点可重组。 |
| 有序轨迹 | 20 次输入，预期 11 帧回复 | 11 帧由现有 Python 编解码器独立验收，其余 9 次无回复，覆盖重试、陈旧序号、回绕、满队列、残帧和过期重握手。 |
| 背光 | 默认版 11 次输入触发 0 次模拟电平变化 | 两种显式极性各执行 2 次预期变化，拒绝其余输入，覆盖错误 CRC、错误会话、ACK 前命令、重复、非法值及租约过期。 |

| ARM ELF | Flash 占用 | 静态 SRAM 含对齐 | 另留异常栈 | 其中 DMA 区 |
|---|---:|---:|---:|---:|
| 默认 | 7,456 B | 6,520 B | 2,048 B | 1,068 B |
| 低有效、暗启 | 7,808 B | 6,528 B | 2,048 B | 1,068 B |
| 高有效、等待命令 | 7,808 B | 6,528 B | 2,048 B | 1,068 B |

[链接脚本](../firmware/f407_freertos/memory.ld)限制为 512 KiB Flash、128 KiB 普通 SRAM，未使用 CCM。三版各检查初始 MSP、复位、三个内核向量、三个外设向量，均无未解析或堆分配符号。可选控制增加 352 B Flash 和 8 B 静态 SRAM。当前收益限于可重复识别接收覆盖、错误帧和误触发。真实中断延迟、物理 DMA 故障恢复、实时吞吐、功耗和屏幕效果未测。回退只需停用该独立构建，现有工程与固件无变动。
