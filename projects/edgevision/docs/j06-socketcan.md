# J06 · Linux 虚拟 CAN 心跳收发

`tools/j06_socketcan.py` 在专用网络命名空间里运行两个独立的 Linux CAN_RAW 套接字。发送端使用[离线心跳提案](j06-can.md)的 `Heartbeat`，接收端只把实际收到并核对过的帧交给 `Monitor`，最后用原始日志独立回放。整个测试不使用 STM32、相机、物理 CAN 控制器或收发器。

## 隔离要求

由普通用户创建临时的用户与网络命名空间。环境须支持 `unshare -Urn`、SocketCAN、vcan、带 JSON 输出的 iproute2 和 Python 3。脚本不请求提权，不加载驱动，不创建、修改或启停网络接口。它只接受固定名称 `vcan0`。单凭接口名不足以通过检查。

脚本核对单用户 UID 映射，并通过 NS_GET_USERNS 确认当前网络命名空间归该用户命名空间所有。只允许存在 `lo` 和 `vcan0`。内核报告的接口类型必须为 `vcan`，链路需已启用。每次绑定前重复验证，直接使用已核实的非零接口索引。任何前提不满足都应停止，不要改用宿主网络或物理 CAN。

## 复跑

在 `projects/edgevision` 下执行。前两条只运行离线夹具。后续命令在一次性命名空间中创建虚拟接口，退出后由内核回收。每次复跑新建取证目录。

```bash
set -eu
python3 -B tests/test_j06_can.py -v
python3 -B tests/test_j06_socketcan.py -v
base="$HOME/edgevision-evidence/perception/J06"
mkdir -p "$base"
run=$(mktemp -d "$base/J06-vcan-XXXXXXXX")
echo "$run"
unshare -Urn sh -ec '
  ip link add dev vcan0 type vcan
  ip link set dev vcan0 up
  python3 -B tools/j06_socketcan.py selftest --out "$1"
' sh "$run/live" >"$run/stdout.log" 2>"$run/stderr.log"
python3 -B tools/j06_can.py replay --log "$run/live/events.jsonl" --out "$run/replay"
```

## 怎么判断结果

- `live/report.json` 的 `VCAN_PASS` 要求完整收发四个经典标准帧，ID 为 `0x181`、DLC 为 8。脚本检查接口、原始帧内容、状态序列及回放一致性。序号依次为 254、255、0、1，验证 8 位回绕。沉默期间出现额外数据会中止测试。
- 前两帧使状态从 `CONFIRMING` 进入 `READY`。暂停发送后分别在心跳年龄达到 300 ms 和 1000 ms 时轮询，应见 `STALE` 和 `OFFLINE`。恢复后的第一帧只到 `CONFIRMING`，第二帧才允许再次报告 `READY`。到达时刻来自主机单调钟，调度抖动可能让实际间隔略长。
- `reconfirm_ms` 从恢复后的第一帧算到第二帧。它包含人为设置的心跳间隔，无法衡量硬件掉线恢复时间。测试保持虚拟接口在线，只暂停发送心跳。没有验证总线仲裁、波特率、物理断线、bus-off 恢复或视觉时延。
- `BLOCKED` 表示运行前提不足，`FAIL` 表示收发或状态核验失败。两者均非零退出。若外层 `unshare` 或 `ip` 先失败，Python 尚未运行，查看本轮 `stderr.log`。离线单测通过和 `REPLAY_COMPLETE` 都不能替代 `VCAN_PASS`。
