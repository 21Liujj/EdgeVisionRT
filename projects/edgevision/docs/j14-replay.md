# J14 · 从实拍输入到可核验的任务回放

[阶段状态](aerial-progress.md) · [交互回放](j14-viewer.md) · [设备台架](j06-workcell.md)

## 本轮结果

在 Jetson Orin Nano 8GB 上将同一组 640×360、30 fps、16 秒的实拍图像完整运行两次。离线命令分别耗时约 67.8 和 68.7 秒，包含推理、回放、单帧语义查询、设备日志复算、录包、读回和页面生成。这些时间不能用作实时延迟或吞吐指标。

- 480 帧进入 J05。可选去重后，框距离和掩膜距离两种几何各产生 8 条事件。两种算法描述同一场景，不能相加当成 16 个独立动作。
- [J07 SDK](j07-sdk.md) 消费 480 条，拒绝 0 条。[ROS 2](j07-ros-replay.md) 读回 MCAP 共 497 条，分别为 480 帧感知、16 个事件和 1 个任务结果。
- [J10](j10-grounding.md) 在第 59 帧根据 `blue water bottle` 选择已有目标 #1。另一次同帧查询 `red umbrella` 得到 UNKNOWN。两次查询不能估计泛化精度。
- J11 实拍结果为 `UNKNOWN / MISSING_TASK_EVIDENCE`。这段素材没有完整指令和目标区域，放置候选的手为 h3，后续分离窗口可核对的是 h6。未用新机位或人工期望补写完成状态。
- [F407 实板](j06-hardware.md)的独立日志有 239 次对时请求，配对 238 次。视频与串口未同时采集。工业台架又是单独的合成场景。
- 两轮的轨迹、事件、撤手证据、C++ 消费统计和最终判断文件 SHA-256 相同。原始推理缓存逐字段比较，480 个 `completed_mono_ns` 记录各次运行的完成时刻，其他字段一致。
- CPU 使用同一份过滤后缓存重复回放 302.35 秒，共 80 轮、38,400 帧，输出一致。尚未完成相机实时长稳、持续 GPU 推理、功耗与掉线恢复验收。

## 复跑方法

在 `projects/edgevision` 运行。每次使用新的输出目录。最小方式只需已有 J05 缓存及跟踪依赖，不访问摄像头或实板。

```bash
python3 -B tools/j14_run.py run --cache "$CACHE" --out "$OUTPUT"
python3 -B tools/j14_run.py verify "$OUTPUT"
python3 -B tools/j14_soak.py --cache "$CACHE" --seconds 300 --out "$SOAK_OUTPUT"
```

完整方式需准备 [J05 原始图像和引擎](j05-real-replay.md)、[Qwen3-VL 桥接程序](j10-grounding.md)、[C++ 消费者](j07-sdk.md)、已加载的 ROS 2 Humble 工作空间及 MCAP 存储插件。模型配置是 JSON 对象，值为设备上的路径。视觉配置包含 `assets`、`seg-engine`、`det-engine`、`wrist-pose`，语义配置包含 `binary`、`llm`、`visual`、`plugin`。

```bash
python3 -B tools/j14_run.py run \
  --images "$FRAMES" --fps 30 --session "$SESSION" --models "$MODELS" --dedup \
  --vlm "$VLM" --query "blue water bottle" --frame 59 \
  --consumer "$CONSUMER" --device-log "$UART_LOG" --mcap \
  --viewer-video "$SOURCE_MP4" --out "$OUTPUT"
python3 -B tools/j14_run.py verify "$OUTPUT"
bash tools/j06_bench.sh --out "$BENCH"
python3 -B tools/j14_viewer.py --run "$OUTPUT" --video "$SOURCE_MP4" \
  --workcell "$BENCH/workcell.json" --out "$REVIEW/EdgeVisionRT.html"
```

`--frame` 从 1 起算。视频必须与图像同源同序。在任务试次中可同时提供 `--instruction`、`--calibration` 和 `--intrinsics`，见 [J11](j11-replay.md)。语义建议只有在候选显式为空、未取消、查询与帧绑定匹配且建议未过期时才可补入。指定人工目标优先。不能使用当前不同机位的标定给历史素材推算终点。

`manifest.json` 记录步骤、输入摘要、产物摘要和状态。`COMPLETE` 代表流程正常结束，任务可以为 UNKNOWN。`DEGRADED` 表示语义阶段发生可恢复回退。核验器读取运行目录，复算文件摘要、行数、阶段绑定和已有的录包统计。单独核验不会重跑推理或解码 MCAP。清单不提供来源认证。额外生成的审阅页应放在目录外。

## 本机交接

本次 Jetson 独立目录为 `~/edgevision-evidence/perception/J14/J14-20261227-afqEB5`。在该目录下执行 `bash replay.sh` 可复用已准备的私有输入、模型及临时依赖，写入新的 `rerun-*` 目录。脚本依赖原有项目、图像、设备日志和临时工作空间。换机请按上面的通用命令准备依赖。MCAP 和 ARM 工具链均为私有目录解包使用。

Windows 本地证据根目录为工作区下的 `EdgeVision-20261227/J14`。`full/` 保留首轮完整清单及所有输出，顶层 `EdgeVisionRT.html` 附加独立总线验证。`bench2/` 有最后一版的 C 心跳向量和台架日志。复跑目录只同步了对照所需文件。影像、原始日志和内核模块均保留在项目源码目录之外。
