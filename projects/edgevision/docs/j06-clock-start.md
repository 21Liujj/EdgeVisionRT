# J06 · 缩短启动对时的前两个间隔

[实板基线](j06-hardware.md)只有一次运行中复位。从看到新 HELLO 到握手完成为 8 ms，到首次观测到时钟关联为 2,095 ms。其中前三次 TIME 请求从首次发起到第三次发起相隔 2,006.779 ms。这里没有测量按键到 HELLO 的时间。

[可选补丁](../tools/j06_clock_start.patch)只改外部 J12 `source-v2` 快照的主机探针 `tools/mcu_bridge_probe.cc`。省略参数或传 `--clock-start-ms 1000` 保持原调度。启用 `--imu 1 --clock 1 --clock-start-ms 200` 时，每次新会话前两个成功排队后的计划间隔为 200 ms，其后恢复 1,000 ms。试验组等待前一请求完成或超时，不叠加在途请求。按成功排队次数控制节奏，丢包时不保证第三次请求就能建立关联。原有的 3 秒窗口、至少 3 个有效时间对、50 ms 调整后 RTT 上限与 500 ms 请求超时保持不变。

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
python3 -B tools/j06_serial.py selftest --probe "$work/probe" --out "$work/baseline"
python3 -B tools/j06_serial.py selftest --probe "$work/start-200" --out "$work/variant"
```

## 验证边界

已在 Windows 临时副本验证补丁无模糊匹配、GCC/G++ 主机构建、参数校验和调度器跨代复位。模拟无延迟时，默认前四次计划发送时刻为 0、1,000、2,000、3,000 ms，试验组为 0、200、400、1,400 ms。这些是计划时刻，尚无新版本实板性能数据。

现有 PTY 测试三代分别取 1、1、3 对，末代可从 `report.json` 的 `accepted_pairs` 计算第三个 `t4_us` 减首个 `t1_us`。它可能在下一次 100 ms 周期的 `clock_status` 前退出。后续需在独立用例中每代收齐至少 4 对，实测第四次恢复常规间隔，并注入丢包、过期和跨代迟到应答。交错重复对照，分别报告建立关联的 P50/P95、未恢复数、超时数及提前发布估计次数。PTY 和实板分表，禁止由计划间隔推算真实收益或对时精度。
