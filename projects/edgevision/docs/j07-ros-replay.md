# J07 · J05 感知与 J11 判断的 ROS 2 回放

[回放脚本](../ros2/edgevision_replay/scripts/j07_replay.py) 从一次离线分析中读取已接纳的帧、手物事件与可选任务报告。所有消息都设置 `schema_version=1` 和 `is_replay=true`，仅使用 `/edgevision/replay/` 命名空间。脚本不打开相机、不运行模型、不向 MCU 或控制服务发送指令。回放结果只能验证数据传递，不能作为任务精度、硬件时延或长稳验收。

## 复现

在 `projects/edgevision` 目录运行。将 `RUN` 指向 J05 的同一次输出，包含 `tracks.jsonl` 和 `events.jsonl`。若使用去重后的事件或 J11 判断，显式指定同一批数据的文件。没有 J11 判断时省略 `--decision`，不会合成结论。先用标准库检查输入。

```bash
RUN=/path/to/j05-run
args=(--run "$RUN")
# 如需使用替代事件或任务报告，按实际文件路径启用以下选项
# args+=(--events "$RUN/events-dedup.jsonl" --decision "$RUN/task-decision.json")
python3 -B ros2/edgevision_replay/test/test_replay.py
python3 -B ros2/edgevision_replay/scripts/j07_replay.py check "${args[@]}"
```

Humble 环境需要 `rclpy`、`rosbag2_py` 以及选用的存储插件。默认使用 `rosbag2_storage_mcap`。只编译接口与回放包，保留原有 `FrameMeta`、服务、Action 和实机节点。构建和回放产物写在仓库外。

```bash
source /opt/ros/humble/setup.bash
export PYTHONNOUSERSITE=1
SRC="$PWD/ros2"
WS=$(mktemp -d)
cd "$WS"
colcon build --base-paths "$SRC" --packages-up-to edgevision_replay
source install/setup.bash
BAG="$WS/replay_j07"
ros2 run edgevision_replay j07_replay record "${args[@]}" --bag "$BAG"
ros2 run edgevision_replay j07_replay verify "${args[@]}" --bag "$BAG"
ros2 bag info "$BAG"
```

`record` 拒绝已有目录。若选择 SQLite3，录制和核验都要追加 `--storage sqlite3`，此结果只计入 SQLite3 验证。两次操作须使用完全相同的输入选项。若文件较长，先截取有完整引用的独立片段，当前版本会在内存里构建整段时间轴。

`verify` 逐条反序列化，核对话题集合、类型、CDR 编码、顺序、包时间与每一项映射字段，包括关键点数组、有效性、RLE 和证据。少一条、多一条或任一字段不符均非零退出。核验只覆盖消息承载的结果，不独立计算 J11 判断，也不核查 `input_sha256` 对应的全部原始文件。

只有显式执行 `publish` 才从源文件向 DDS 发布。建议在隔离的本地 ROS 域启动接收端，再运行以下命令，避免把离线话题接入控制逻辑。

```bash
ROS_LOCALHOST_ONLY=1 ros2 run edgevision_replay j07_replay publish "${args[@]}" --rate 1
```

`publish` 的输出计数代表调用发布的数量，接收数需由订阅端单独统计。普通 `ros2 bag play` 会重放录制时的原消息，因而保留零值的离线 `header.stamp`。

## 消息与时间

| 话题后缀 | edgevision_interfaces/msg | 发布 QoS | 来源 |
|---|---|---|---|
| `perception` | `PerceptionResult` | best effort，深度 5 | 每个接纳的帧，允许空手、空目标 |
| `events` | `InteractionEvent` | reliable，深度 10 | 每条事件，用 `(geometry, event_id)` 唯一标识 |
| `decision` | `TaskDecision` | reliable，深度 10 | 可选的一条 J11 报告，保留 `UNKNOWN` 和具体原因 |

- [契约草案](j07-result-contract.md)中的采集元数据留给实机路径。当前回放直接使用 `session/generation/frame_id/t_ns/width/height`，不伪造驱动或主机时钟。原图像素框为浮点 `[x1,y1,x2,y2]`，保留亚像素。每只手的 21 个点按 `x0,y0,…,x20,y20` 存储，逐点保留分数与有效性。目标锚点使用像素，掩膜为 COCO RLE 字符串，空串表示缺失。可选数值必须先看对应 `has_*` 标记。
- 源帧以 `(session,generation,frame_id)` 关联。同一代次帧号与视频时间 `t_ns` 均须严格递增，拒绝旧代次、已经切出的会话及孤立事件。事件的 `t_s` 按微秒舍入，与关联帧相差不得超过 1 微秒。发生 `SESSION_CHANGED` 时，旧操作的身份保留在 `event_id` 中，消息帧键指向触发中断的新流首帧。
- 包时间轴从 1 秒开始，保留同一段的帧间隔。同帧事件按源顺序各加 1 纳秒，切换代次或会话时下一帧紧跟前一条记录，最后附任务报告。该排序时间不代表采集或处理耗时。离线包的 `header.stamp` 为零，节点发布时才写 ROS 时间。感知与事件的 `header.frame_id` 是 `camera_optical_frame`，任务报告留空。
- 任务报告只映射显式提供的流、目标和末帧。未知项不会从文件末帧或最近物品猜测。保留 `evidence_json`、`input_sha256_json` 供追查；事件证据保留在 `evidence_json`。没有相机标定或外部测量时，回放不会推算毫米坐标。
