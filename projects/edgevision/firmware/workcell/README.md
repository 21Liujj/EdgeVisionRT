# F407 台架 · CAN 心跳与 Modbus RTU 输入寄存器

两个 C99 模块可以独立编译。主机测试使用合成向量，不打开 USB-CAN 或串口。

## CAN 心跳打包

[can_heartbeat.h](can_heartbeat.h) 和 [can_heartbeat.c](can_heartbeat.c) 对应 [J06 Python 心跳协议](../../tools/j06_can.py)。台架约定经典 CAN 标准数据帧 ID `CAN_HEARTBEAT_ID = 0x181`，DLC `CAN_HEARTBEAT_DLC = 8`。模块仅生成 8 字节载荷，ID 和 DLC 由调用方单独设置。未接入 HAL、定时器、收发器或 USB-CAN，未验证物理收发。ID 只在隔离台架提案内分配。

|字节|字段|约定|
|---|---|---|
|0、1|`seq`、`generation`|分别为序号和启动代次，各占一个字节。调用方管理 255 到 0 的回绕。|
|2、3|`status`、`fault`|状态 0 启动中，1 就绪，2 故障。故障时编号为 1–255，其他状态编号为 0。|
|4–7|`tick_ms`|节点单调毫秒计数的低 32 位，小端序。|

`can_heartbeat_pack(dst, capacity, &beat)` 成功时返回 8。指针为空、空间不足、字段越界或状态与故障编号不一致时返回 0，保留原缓冲区。调用方应丢弃本次结果，不得误用上一帧。输入结构体 `can_heartbeat_t` 使用宽整数来检查范围，禁止直接复制结构体作为载荷。

在本目录运行以下命令。自测的 `--vectors` 模式只在标准输出写入 8 行 JSON，覆盖启动、就绪、序号和计时回绕、故障、重启与再次就绪。每行的 `at_ms` 是合成的主机接收时刻。Python 按原始字段重打包并对比，再提取四个事件字段交给监视器回放。

```bash
mkdir -p build
gcc -std=c99 -Wall -Wextra -Werror can_heartbeat.c test_can_heartbeat.c -o build/test_can_heartbeat
./build/test_can_heartbeat
./build/test_can_heartbeat --vectors > build/heartbeat.jsonl
PYTHONPATH=../../tools python3 -B - <<'PY'
import json
import j06_can as hb
with open('build/heartbeat.jsonl') as src:
    rows = [json.loads(line) for line in src]
assert len(rows) == 8
for row in rows:
    beat = hb.Heartbeat(*(row[k] for k in ('seq', 'generation', 'status', 'fault', 'tick_ms')))
    assert row['can_id'] == hb.CAN_ID and row['dlc'] == 8
    assert beat.encode().hex() == row['data']
events = [{k: r[k] for k in ('at_ms', 'can_id', 'dlc', 'data')} for r in rows]
report = hb.replay(events)
assert report['counts']['accepted'] == 8
assert report['final']['node_ready']
print([r['state'] for r in report['trace']])
PY
```

使用 Arm GNU 工具链时，可单独编译 Cortex-M4 对象文件。该步骤不链接固件，不刷机。

```bash
mkdir -p build
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -ffreestanding -std=c99 -Wall -Wextra -Werror \
  -c can_heartbeat.c -o build/can_heartbeat.o
```

## Modbus RTU 输入寄存器客户端

固件只需 [modbus_input.h](modbus_input.h) 和 [modbus_input.c](modbus_input.c)。核心使用 C99、固定长度缓冲和按值返回的结果，不申请堆内存，不依赖 HAL、操作系统或串口。它生成一次查询并验证一个完整响应。收发方向、DMA、分帧、超时和样本新鲜度由上层负责。主机测试与 CLI 不访问设备。

### 台架提案

固定站号 1，功能码 `0x04`，起始偏移 0，连续读取 3 个输入寄存器。不发送写命令或 `0x03`。寄存器从零编址，每个值按高字节在前传输，见 [Modbus 应用协议 §6.4](https://www.modbus.org/file/secure/modbusprotocolspecification.pdf#page=16)。下表仅定义本台架的候选映射，接入具体设备前须核对其寄存器表。

|偏移|uint16 字段|约定|
|---|---|---|
|0|`presence`|只接受 0 或 1|
|1|`sample_counter`|采样计数，允许 65535 回绕到 0|
|2|`fault_code`|0 正常，非零表示设备报告故障|

### 主机复算

在本目录执行。编译产物放在单独的构建目录中。

```bash
mkdir -p build
gcc -std=c99 -Wall -Wextra -Werror modbus_input.c test_modbus_input.c -o build/test_modbus_input
gcc -std=c99 -Wall -Wextra -Werror modbus_input.c cli.c -o build/modbus_input_cli
./build/test_modbus_input
./build/modbus_input_cli request
./build/modbus_input_cli decode 01040600011234000019e5
./build/modbus_input_cli decode "01 84 02 c2 c1"
```

最后一条故意演示异常响应，退出码为 1。也可用 CMake 同时构建和测试两个模块，作为子目录引入时仅生成静态库 `modbus_input` 和 `can_heartbeat`。

```bash
cmake -S . -B build-cmake
cmake --build build-cmake
(cd build-cmake && ctest --output-on-failure)
```

|报文字节，十六进制|预期结果|
|---|---|
|`01 04 00 00 00 03 b0 0b`|请求，CLI 输出连续小写十六进制|
|`01 04 06 00 01 12 34 00 00 19 e5`|`{"status":"OK","presence":1,"sample_counter":4660,"fault_code":0}`|
|`01 04 06 00 01 ff ff ab cd e3 d2`|报文有效，计数 65535，故障码 43981|
|`01 84 02 c2 c1`|`{"status":"EXCEPTION","exception_code":2}`|
|`01 04 06 00 01 12 34 00 00 19 e4`|`{"status":"BAD_CRC"}`|

CLI 只接受完整帧，允许用引号包裹带字节间空白的 HEX。成功返回 0，协议拒绝或异常返回 1，调用参数或 HEX 语法错误返回 2。测试向量覆盖截断、粘包、错误站号、功能码、字节数、非法 presence 和正常帧及异常帧的每个单比特翻转。这些字节用于可复算测试，未采自现场设备。

### 接口和收发边界

- `modbus_input_request(dst, capacity)` 成功写入 8 字节。空指针或容量不足时返回 0 且不写入。
- `modbus_input_crc16(data, len)` 覆盖站号至数据末尾。初值 `0xffff`，右移多项式 `0xa001`，无末次异或，线路上 CRC 低字节在前。[CRC-16/MODBUS 校验值](https://reveng.sourceforge.io/crc-catalogue/all.htm#crc.cat.crc-16-modbus)对 ASCII `123456789` 为 `0x4b37`。
- `modbus_input_decode(adu, len)` 接收含 CRC 的完整响应。正常帧恰为 11 字节，异常帧恰为 5 字节。仅 `MODBUS_INPUT_OK` 可读取三个寄存器，且仍须检查 `fault_code`。仅 `MODBUS_INPUT_EXCEPTION` 可读取 `exception_code`。失败时不得将清零的字段解释为无物或正常，也不得刷新旧样本时间戳。

F407 端应采用以下半双工收发顺序。这里描述的是后续串口驱动的约定，本库不包含驱动。

1. 同一总线仅留一个在途请求。核实收发器 DE、接收使能极性与串口格式。总线空闲至少 t3.5 后再使能驱动，发送完整请求。
2. 提前准备接收缓冲。最后一字节交给 USART 后继续等待本次发送的 **USART TC**，再释放 DE 并立即进入接收。DMA 搬运完成或 TXE 置位时，最后一个停止位可能仍在发送。参见 [ST AN3070 §2](https://www.st.com/resource/en/application_note/an3070-managing-the-driver-enable-signal-for-rs485-and-iolink-communications-with-the-stm32s-usart-stmicroelectronics.pdf#page=6)。
3. 按[串行链路指南 V1.02 §2.5.1](https://www.modbus.org/file/secure/modbusoverserial.pdf#page=13)分帧。速率不超过 19200 bit/s 时，按实际字符位数计算 t1.5、t3.5。更高速率下推荐分别取 750 µs、1750 µs。两字节之间的静默超过 t1.5 且未达到帧间隔时，丢弃残帧。静默达到 t3.5 后才确认帧边界。单次 IDLE 通知不足以确认边界。超过 11 字节时丢弃整段直至重新空闲，禁止截取前 11 字节冒充有效帧。
4. 从请求发送完成起，用单调时钟设置独立的响应截止时间，覆盖从站处理、回复传输和分帧等待。按实际设备规格设定，不用 t3.5 代替响应超时。超时或 UART 溢出时使本轮数据失效，丢弃迟到字节，待总线恢复空闲并满足设备的最大响应延迟约束后再发新请求。RTU 无事务号，相同查询的迟到响应可能与新回复无法区分。计数重复、设备重启与回绕须结合采样周期和会话单独判断。
