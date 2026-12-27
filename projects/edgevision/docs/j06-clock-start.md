# J06 · 缩短启动对时的前两个间隔

[实板基线](j06-hardware.md)只有一次运行中复位。从看到新 HELLO 到握手完成为 8 ms，到首次观测到时钟关联为 2,095 ms。其中前三次 TIME 请求从首次发起到第三次发起相隔 2,006.779 ms。这里没有测量按键到 HELLO 的时间。

[可选补丁](../tools/j06_clock_start.patch)只改外部 J12 `source-v2` 快照的主机探针 `tools/mcu_bridge_probe.cc`。省略参数或传 `--clock-start-ms 1000` 保持原调度。启用 `--imu 1 --clock 1 --clock-start-ms 200` 时，每次新会话前两个成功排队后的计划间隔为 200 ms，其后恢复 1,000 ms。试验组等待前一请求完成或超时，不叠加在途请求。按成功排队次数控制节奏，丢包时不保证第三次请求就能建立关联。原有的 3 秒窗口、至少 3 个有效时间对、50 ms 调整后 RTT 上限与 500 ms 请求超时保持不变。

## 2026-12-27 · Jetson Linux 伪终端对照

两组使用同一个 Linux 主机探针，SHA-256 为 `43c36d2ebce74170cb76effee23aa08172093b8a11a9163d9463dcfdc2592587`。A 使用默认 1,000 ms 间隔，B 使用 `--clock-start-ms 200`。每组 3 次，执行顺序为 AB、BA、AB。[逐次汇总](../evidence/2026-12-27/clock-pty.json)按轮次和组别列出，每次运行的三代会话分别接受 1、1、3 个 TIME 对，每次共 5 对，超时均为 0。

每次只取末代会话的一次观测，计算首个请求排队的主机时间 `t1` 到第三个完整应答的主机时间 `t4`。下表将 `third_reply_since_first_us` 除以 1,000，单位为 ms。

|轮次|执行顺序|A 默认|B 缩短启动间隔|
|---|---|---:|---:|
|1|AB|2,022.835|417.799|
|2|BA|2,022.855|417.502|
|3|AB|2,023.281|417.558|
|组内中位数|各 3 次|2,022.855|417.558|

两组中位数相差 1,605.297 ms，B 比 A 缩短 79.36%。本次 PTY 只模拟换代与串口重开，未对 F407 做物理复位。该计时不包含 HELLO 和握手，不能与实板的 2,095 ms 直接相减，也不能据此推断实板恢复时间或时钟精度。

## 从锁定源码副本构建

Linux 下从 `projects/edgevision` 执行。将环境变量 `DONOR` 指向自己持有的上述快照根目录。以下命令仅在临时目录应用补丁，使用[已有伪终端测试](j06-serial.md)对照同一二进制。

```bash
set -eu
project=$PWD
work=$(mktemp -d)
mkdir "$work/tools"
cp "${DONOR:?}/tools/mcu_bridge_probe.cc" "$work/tools/"
cp -R "$DONOR/include" "$DONOR/src" "$work/"
(
  cd "$work"
  echo '78bd0b9aa06cefabf90c5e9d238962ca211fbf9d8ef8db1c30e215f931cbb0ea  tools/mcu_bridge_probe.cc' | sha256sum -c -
  patch --fuzz=0 -p1 < "$project/tools/j06_clock_start.patch"
  echo '76a799dccdc4789d12431d3ddb81eff069c28e92146e4f0467a53860a42d420f  tools/mcu_bridge_probe.cc' | sha256sum -c -
  gcc -std=gnu11 -Iinclude -c src/edge_serial.c src/edge_parser.c src/edge_protocol.c
  g++ -std=c++17 -Iinclude -pthread tools/mcu_bridge_probe.cc src/io/mcu_session.cc \
    src/io/imu_stream.cc src/io/clock_association.cc edge_serial.o edge_parser.o edge_protocol.o -o probe
  cat > start-200 <<'SH'
#!/bin/sh
exec "$(dirname "$0")/probe" "$@" --clock-start-ms 200
SH
  chmod +x start-200
)
echo "$work"
sha256sum "$work/probe"
for trial in 1-probe 1-start-200 2-start-200 2-probe 3-probe 3-start-200; do
  python3 -B tools/j06_serial.py selftest --probe "$work/${trial#*-}" --out "$work/$trial"
done
```

## 验证边界

已在 Windows 临时副本验证补丁无模糊匹配、GCC/G++ 主机构建、参数校验和调度器跨代复位。模拟无延迟时，默认前四次计划发送时刻为 0、1,000、2,000、3,000 ms，试验组为 0、200、400、1,400 ms。这些是计划时刻，尚无新版本实板性能数据。

复算时取各次 `report.json` 中 `accepted_pairs` 的末代 3 对，计算第三个 `t4_us` 减首个 `t1_us`。探针可能在下一次 100 ms 周期的 `clock_status` 前退出。后续需在独立用例中每代收齐至少 4 对，实测第四次恢复常规间隔，并注入丢包、过期和跨代迟到应答。实板另做交错重复对照，报告建立关联的 P50/P95、未恢复数、超时数及提前发布估计次数。
