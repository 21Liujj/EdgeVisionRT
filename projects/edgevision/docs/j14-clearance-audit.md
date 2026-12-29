# J14 · 第 269 帧以后，放瓶的手去了哪里

2026-12-30 复核 [J14 实拍回放](j14-replay.md) 的一段 640×360、30 Hz、480 帧记录。Jetson 用冻结程序重新推理一次。Windows 从旧缓存重做跟踪、事件、C++ 消费、撤手与任务判定，另对旧包重新解码。板端推理与 6 次缓存重放共用同一段输入，独立片段数为 1。

**结论**　[去重](j05-real-replay.md)消除了第 235 帧的目标冲突，恢复了第 269 帧的放置候选。随后原手 h3 仅有两帧框已远离瓶子，关键点均不足。第一次持续分离的手是 h6，无法确认原手撤离。两组的任务状态均为 `UNKNOWN / MISSING_TASK_EVIDENCE`。本例不改变 DROID 的 0/21 完成召回。

## 撤手失败的证据

[逐段复算](../evidence/2026-12-30/j14-clearance.json)按框和掩膜分别追踪同一事件，不能合并计成两次放置。h3 对物体 1 的接近、抓取候选、移动分别出现在第 129、140 和 234 帧。第 234 帧另一只手 h5 的竞争在两组均被拒绝。下表的距离按所有可见手框至物体框的最小边缘距离计算。阈值为画幅对角线的 2%，约 14.69 px。

| 帧号，含两端 | 手部观测 | 可用证据 |
|---|---|---|
| 269–409 | 141 帧均为 h3，每帧有 7–21 个有效关键点 | 框距始终为 0 px。物体锚点静止足以触发 PLACE，不能推断手已移开 |
| 410、412 | h3 框距分别为 41.28、81.31 px | 分别只有 3、0 个有效点，低于至少 5 点的要求 |
| 411、413–415 | 无手框 | 第 411 帧起原手观测已不连续。空帧不能证明分离 |
| 416–428 | 连续 13 帧可核对 h6，框距 139.5–204.935 px | 端点相差 0.40 秒，距 PLACE 到窗口结束共 5.30 秒。只达到 VISIBLE_HANDS_CLEAR_UNCONFIRMED |
| 441 | h3 产生 HAND_LOST | 这是状态机发出未知的帧，实际观测更早中断 |

[HandTracker](../tools/j05_pipeline.py) 保留最近 0.5 秒的框，要求配对 IoU 严格大于 0.2。第 412 帧的 h3 与第 416 帧 h6 间隔 133,333,333 ns，IoU 为 0.053777。旧框尚未过期，但交叠不足。即使放宽 IoU，也补不回中间缺少的手框和关键点，且可能串手。保留原门限。后续应在带独立手身份和释放标注的样本上比较漏框、错接和误报完成。

第 59 帧的旧 J10 结果选中目标 1，已核对其帧号、会话、代次、图像清单摘要与候选列表。该选项不能代替预先给出的任务指令。J11 还缺目标候选、起点区、终点区、桌面接触区间、操作结束标志、判定时刻和标定，共 8 个缺项。没有修改标签或重启语义服务。

## Jetson 新推理

从原 J14 证据目录执行 `bash replay.sh`，新建 `rerun-QraRk5lE/full`。冻结版离线流程耗时 74.754 秒。480 帧产生 16 条事件，C++ 接收 480/480，拒绝 0。板端录包后读回 497 条，其中感知 480、事件 16、任务 1。J11 仍为 UNKNOWN。计时包含多项处理和读写，不是在线单帧时延。

对比同目录原 `full`，`vision/` 和 `inference/` 下的 tracks、events、rejects 均一致，撤手、任务判定和 C++ 消费日志也一致。原始推理缓存的 480 行仅 `completed_mono_ns` 改变。[新轮审计](../evidence/2026-12-30/j14-jetson.json)复得第 412–416 帧间隔 133,333,333 ns、IoU 0.053777 和 h6 分离窗。新轮沿用板端 ROS 读包，独立 CDR 解码只在 Windows 对旧包执行，所以新轮报告的 `mcap` 为空。两份报告其余字段相同。旧视频与独立 UART 记录未同时采集，不提供光学时延或相机长稳证据。

## 缓存 A/B 和成本

[逐轮数值与源码摘要](../evidence/2026-12-30/j14-cache-windows.json)记录 A1、B1、B2、A2、A3、B3。固定 `full/inference/frames.jsonl`，A 直接跟踪，B 仅增加 `--dedup`。B 对唯一配对的同类嵌套框和掩膜执行既有去重，13/480 帧各去掉一个瓶子候选。A 对照旧 `inference/`，B 对照旧 `vision/`。6 轮各自的 tracks、events、rejects 只将 CRLF 归一化为 LF 后，18/18 份 JSONL 的 SHA-256 与对应的 Jetson 输出一致。未修改原文件。

| 指标 | A 直接回放 | B 可选掩膜去重 |
|---|---:|---:|
| 单轮事件行数，框 / 掩膜 | 7 / 7 | 8 / 8 |
| 包含原手 PLACE 的轮数 | 0/3 | 3/3 |
| 确认原手撤离的轮数 | 0/3 | 0/3 |
| 单轮 C++ 接收 / 拒绝 | 480 / 0 | 480 / 0 |
| 单轮手 / 物体记录数 | 448 / 993 | 448 / 963 |
| 3 轮流程耗时，秒 | 21.015、8.640、11.079 | 11.453、9.907、10.312 |
| 单独去重阶段，秒 | 无 | 1.407、1.204、1.343 |

额外的离线去重阶段中位数为 1.343 秒，包含 Python 启动、解码掩膜及读写缓存。流程计时取清单中的单调时钟差，含 C++ 和任务判定，未计本页独立审计。首轮波动明显，无法由总时长中位数推断在线加速。未测此轮板端功耗及内存。回退只需去掉 `--dedup`，默认关闭。

## 旧清单、独立读包和版本

- 对冻结的 `full/` 执行 `j14_run.py verify`。新工具再从原 tracks 和 events 重算 J05 及无指令的 J11。可选 `--mcap` 逐条解码原始 CDR，按存储顺序核对话题、类型、合成时间、源帧时间、消息字段和最终判定。独立读回 480 条感知、16 条事件、1 条任务，共 497/497。此处未重录 ROS 包、未测在线 QoS。
- 本地第二份 `rerun-*/full` 只同步了清单列出的 41 项中的 5 项。5 项摘要均匹配本轮清单。两份原始推理缓存逐行比较，480 行只差 `completed_mono_ns`。缺失项不计核验通过。
- 本机工作树基于 `ce2c709`。旧清单的 8 个脚本中，6 个与本地字节相同。`j14_run.py` 和 `j14_viewer.py` 摘要不同。证据中 `source_sha256` 为本地文件，`differs_from_frozen` 为有差别的旧值。Windows 只重放缓存，Jetson 新推理使用板端冻结程序。
- Windows Python 3.11.9，依赖版本见汇总。C++ 采用 MSYS2 UCRT64 g++ 15.2.0 和 nlohmann_json 3.12.0 直接构建。最初缺 OpenCV，安装中部分下载不完整，校验失败的包未使用。经隔离环境补齐和包摘要复核后重新创建输出目录完成六轮。使用 `tests/test_perception_result.cc` 验证 C++ 解析及流门控。J05、J11、J14 和 ROS 回放共 9 份 Python 测试的 86 项通过，其中 TCN 因果性用独立的 PyTorch CPU 环境补跑。

## 复算

在 `projects/edgevision` 中，`F` 指原始完整 `full` 目录，`D` 指新建的外部证据目录。只做撤手审计可去掉 `--mcap`，仅需标准库。带读包的归档复算需安装 `mcap` 和 `mcap-ros2-support`。只支持同一会话、同一代次、无任务标注的完整回放和单文件 MCAP。

```bash
python3 -B tests/test_j14_clearance_audit.py
python3 -B tools/j14_run.py verify "$F"
python3 -B tools/j14_clearance_audit.py --run "$F" --mcap --out "$D/audit.json"
python3 -B tools/j14_clearance_audit.py --run "$F" --mcap --check evidence/2026-12-30/j14-clearance.json
```

下例用 Bash 重建两组缓存对照。需可用的 C++ 头文件依赖、NumPy、OpenCV、SciPy、pycocotools。Windows 可将 `consumer` 路径替换为带 `.exe` 后缀的构建产物。

```bash
set -eu
g++ -std=c++17 -O2 -Iinclude -I"$JSON_INCLUDE" src/perception/perception_result.cc \
    tools/perception_consumer.cpp -o "$D/consumer"
for trial in A1 B1 B2 A2 A3 B3; do
    opts=()
    if [[ $trial == B* ]]; then opts=(--dedup); fi
    python3 -B tools/j14_run.py run --cache "$F/inference/frames.jsonl" \
        --consumer "$D/consumer" --out "$D/$trial" "${opts[@]}"
    python3 -B tools/j14_clearance_audit.py --run "$D/$trial" --out "$D/$trial.json"
done
```

[新板端撤手汇总](../evidence/2026-12-30/j14-jetson.json)由当前工具读取冻结程序的新输出。可对该轮运行 `python3 -B tools/j14_clearance_audit.py --run "$F" --check evidence/2026-12-30/j14-jetson.json`。此汇总的 mcap 为空，新轮 497 条来自原生 ROS 2 录包读回。原包另有独立解码核对。
