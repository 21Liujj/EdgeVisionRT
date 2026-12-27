# 同一批机器人视频上的检测、轨迹与千问

2026-12-27 · Jetson Orin Nano 8GB · [阶段进度](aerial-progress.md) · [可复算结果](../evidence/2026-12-27/flow/) · [调度与干扰](agent-products.md)

**决策**　保留原有 Qwen3-VL-2B-Instruct FP16 引擎。视觉剪枝节省了空间和少量请求时间，但有效回答损失大。轨迹提示降低拒答率，同时降低评分命中。两项变体均不进入任务执行路径。

## 从原始视频到任务结果

复用[同一组 DROID 输入](j13-droid28.md)，取自 teetone/RoboReward 官方验证集。28 组相关轨迹，77 个不同视频，130 条指令，包含改写目标和截短片段。它们构成一个开发诊断集。参考标签只在主机评分，标签为 5 的共 21 条。COCO 提供检测器类别定义和独立精度基准。这里没有逐帧目标框真值。

1. [导出与解码](../tools/j13_flow.py)只向端侧传匿名映射、原视频和已有的盲测六帧输入。mapping 绑定任务号、视频与拼图摘要、抽帧索引、帧总量、末帧间隔。对冻结的 320×192、10 Hz 文件按已查验的时间轴重建帧时刻，逐片核验哈希，解码到 EOF。
2. 11,865 帧逐帧运行同一 M3 YOLOv8n TensorRT FP16，沿用 RGB 640 letterbox、分数大于 0.25 和分类 NMS IoU 0.7。共 29,949 个框，1,199 帧无框。解码、推理、跟踪与写盘共 155.93 秒。每段独立重置，同类贪心 IoU 至少 0.3，容忍两帧缺失，累计命中三次确认。轨迹 ID 仅代表片内关联。
3. [轨迹摘要](../tools/j13_hints.py)检查整文件、帧号、时间、拼图和任务绑定，按杯瓶优先、观测次数排序，取至多 3 条，写入类别、出现次数及首末帧框中心。129 条任务有轨迹可用。用[原版评分入口](../tools/j13_resident.py)在同一幅六帧拼图和同一指令后附加摘要，任务分数由模型重新生成。另 1 条提示无稳定轨迹。系统不使用人手骨架代替机械臂。
4. [ROS 2 Humble MCAP](../tools/j13_flow_bag.py)写入并逐条读回 11,865 条感知和 130 条任务记录。每条任务关联该视频的末帧和图像、轨迹摘要。跨片 bag 时间为合成时轴，保留片内时间。进度分仅作证据，执行状态均为 UNKNOWN。未启动执行器，也未接入 STM32 实时控制。

## 模型本身改了什么

[结构化裁剪](../tools/j10_prune_visual.py)仅改千问视觉编码器的 24 个前馈块，隐藏宽度 4096 → 3584。按第一层权重行含偏置的 L2 范数乘第二层对应列 L2 范数保留通道，两层同步切片。共减 25,178,112 个参数。无训练、校准或蒸馏。原图和新图都用同一 visual_build 参数重新生成 TensorRT 引擎，视觉引擎 826,913,940 → 776,836,948 字节，约小 6.06%。语言引擎、插件和输入保持相同。此项不涉及语言权重 INT8、KV cache 量化或 QAT。

| 条件，按运行顺序 | 已答 / 130 | 完全正确 / 130 | 判完成 TP / FP | 单次请求中位数 ms | P95 ms |
|---|---:|---:|---:|---:|---:|
| 重建原版 A | 105 | 24 | 0 / 0 | 287.88 | 294.30 |
| 剪枝 B | 55 | 16 | 0 / 0 | 281.38 | 287.75 |
| 剪枝 B 再跑 | 55 | 16 | 0 / 0 | 280.77 | 286.71 |
| 重建原版 A 再跑 | 105 | 24 | 0 / 0 | 289.37 | 294.49 |
| A 加轨迹提示 | 121 | 19 | 0 / 0 | 346.84 | 352.89 |
| 旧部署引擎，历史记录 | 107 | 25 | 0 / 0 | 297.68 | 303.78 |

单进程串行推理，每组 130 次请求，另两次重复检查不计入分母。时延计模型请求，排除进程加载和前序检测。旧部署引擎与重建原版摘要不同。模型变更只与同配置重建的 A 配对，不能把旧引擎差异全算到剪枝。两次运行顺序相反，剪枝中位请求约少 2.3% 和 3.0%。仅 45 条双方都给分，平均绝对误差 1.067 → 1.333。

加轨迹后输入 token 中位数 428 → 549。原来作答的 105 条里 22 条误差变小，30 条变大，53 条相同。共同作答 MAE 从 1.267 增至 1.362。加入摘要同时改变了上下文长度，不能据此单独归因于检测器。各版本都未正确报出 21 个完成任务中的任何一个。下一项实验应把目标定位、容器定位、末帧关系与释放拆开评测，增加等长无信息对照，在独立源轨迹验证。

## 跳检能否改善业务

用[同一批完整视频](../tools/j09_task_replay.py)验证。两条路径共享解码、逐帧同类框关联、轨迹提示、拼图、指令与重建原版千问。动态路径仅在目标稳定时以光流传播框，最多两帧。传播框与新检测分开标记，不编造置信度。复跑逐帧路径后核对[文本摘要](../evidence/2026-12-27/flow/hints-check.json)，130 条与此前逐帧融合输入全部相同，复用其评分。动态版只有 25 条提示与之相同，全部 130 条重新评分。

| 指标 | 逐帧检测加轨迹 | 动态检测加轨迹 |
|---|---:|---:|
| YOLO 调用数 | 11,865 | 6,471 |
| 感知阶段离线耗时 | 155.22 s | 97.43 s |
| 模块感知阶段能量估计 | 1,615.3 J | 973.6 J |
| 已回答 / 130 | 121 | 120 |
| 等级精确 / 130 | 19 | 18 |
| 完成等级召回 | 0/21 | 0/21 |
| 错报完成 | 0/109 | 0/109 |

**调用减少 45.46%，感知阶段能量低约 39.73%，精确命中少 1 条。** [配对结果](../evidence/2026-12-27/flow/task-score.json)中，共同作答 119 条，4 条误差变小、5 条变大、110 条不变，两组 MAE 同为 1.395。[逐条检查](../evidence/2026-12-27/flow/tasks.csv)发现验证行 2479 和 2524 得到纠正，2448 和 2394 改错，2523 从正确变为拒答。不能从一条净差断言算法必然退化。六帧无提示对照答对 24 条，仍应保留。下一版先定位这三条损失发生在哪个目标或阶段，用不同源轨迹复验。

测量顺序为动态、逐帧，各一轮，非固定帧率。5 帧预热后计从解码到框输出的时间，含策略、光流和该阶段的数据记录，不含加载、摘要生成、磁盘归档或千问。按照 [NVIDIA Jetson 电源监测说明](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)只读 INA3221 的 VDD_IN，约 100 ms 同步采样毫伏和毫安，按单调时钟梯形积分，区间边界插值。计模块输入能量，包括运行时其他负载，不扣空闲，不代表墙插或单模型能耗。任务完成正确数为零，每个正确完成任务的能耗无定义。

## 复现

使用[既有数据及盲输入](j13-droid28.md)。主机运行 prepare，只传其输出及六帧盲测文件到板端。评分时再将每组 run.json、audit.jsonl、predictions.jsonl 传回主机。证据中有[引擎摘要](../evidence/2026-12-27/flow/engines.json)和[逐层裁剪摘要](../evidence/2026-12-27/flow/report.json)。每次选择全新输出目录。

```bash
python3 tools/j13_flow.py prepare --source "$SOURCE" --media "$MP4_DIR" --out export
python3 tools/j13_flow.py detect --mapping export/mapping.json --clips export/clips --engine "$M3" --out det
python3 tools/j10_prune_visual.py --source "$VISUAL_ONNX" --out slim --keep 3584
export EDGELLM_PLUGIN_PATH="$PLUGIN"
for pair in "$VISUAL_ONNX:control" "slim:pruned"; do
  "$VISUAL_BUILD" --onnxDir "${pair%:*}" --engineDir "$PWD/${pair##*:}" \
    --minImageTokens 4 --maxImageTokens 1024 --maxImageTokensPerImage 512
done
# 两个 J10 JSON 只改 visual，分别指向 control/visual 和 pruned/visual。
for tag in control pruned pruned_repeat control_repeat; do
  python3 tools/j13_resident.py --blind "$BLIND" --vlm "${tag%_repeat}.json" --out "run-$tag"
done
python3 tools/j13_resident.py --blind "$BLIND" --vlm control.json --out fused --tracks det
for mode in adaptive full; do
  PYTHONPATH=agent python3 tools/j09_task_replay.py --mode "$mode" --mapping export/mapping.json \
    --clips export/clips --engine "$M3" --out "det-$mode"
done
python3 tools/j13_resident.py --blind "$BLIND" --vlm control.json --out skip --tracks det-adaptive
python3 tools/j13_flow_score.py --source "$SOURCE" --run every_frame=fused --run adaptive=skip --out task-score.json
# 先加载 J07 ROS 接口和 MCAP 插件的环境。
python3 tools/j13_flow_bag.py --tracks det/tracks.jsonl --decisions fused/decisions.jsonl --out bag
python3 tools/j13_flow_score.py --source "$SOURCE" --run control=run-control --run pruned=run-pruned \
  --run pruned_repeat=run-pruned_repeat --run control_repeat=run-control_repeat --run fused=fused --out score.json
python3 evidence/2026-12-27/flow/verify.py
```

公开 CSV 中 vision_ms 是桥接库报告的 vision_mean_ms，仅作运行记录。性能表统一用主机单调时钟的单请求时长。原始视频、模型、带路径请求、串口和个人图像留在本地。
