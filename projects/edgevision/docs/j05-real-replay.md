# J05 · 蓝色瓶子实拍回放

## 这次验证了什么

Jetson 录制了一段单只蓝色瓶子的 480 帧视频，STM32F407 未参与。两次回放使用同一份逐帧感知缓存，只改变跟踪前的同类掩膜去重。

| 回放 | 观察结果 |
|---|---|
| 原始缓存 | 第 234 帧出现同一瓶子的整瓶框和局部框。后续发生目标 ID 冲突，动作链未得到 `PLACE`。 |
| 启用可选去重 | 480 帧中有 13 帧的检测列表变化。第 269 帧（约 8.93 秒）出现 `PLACE`，此时手仍接触瓶子。 |

这段素材用于发现问题和检查改法。尚需独立的双瓶交叉、遮挡和错拿样本评估误合并率。Jetson 上去重工具测试通过 6/6。另用 180 帧半合成缓存回放，去重改变了 0 帧，并执行了六类故障注入。实拍与半合成结果分开记录。

## 复跑

在 `projects/edgevision` 下使用原 J05 Python 环境。把 `REAL` 和 `SYN` 分别设为实拍、半合成原始 `frames.jsonl` 路径。每次创建新目录，原始缓存保持不变。

```bash
set -e
: "${REAL:?需要实拍缓存路径}" "${SYN:?需要半合成缓存路径}"
out=$(mktemp -d "${TMPDIR:-/tmp}/j05-replay-XXXXXXXX")
echo "$out"
python3 -B tests/test_j05_mask_dedup.py -v
python3 -B tests/test_j05_clearance.py -v
python3 -B tools/j05_mask_dedup.py --cache "$REAL" --out "$out/control"
cmp "$REAL" "$out/control/frames.jsonl"
python3 -B tools/j05_mask_dedup.py --cache "$REAL" --out "$out/filtered" --apply
for v in control filtered; do
  python3 -B tools/j05_pipeline.py replay --cache "$out/$v/frames.jsonl" --out "$out/$v-run"
  python3 -B tools/j05_clearance.py --run "$out/$v-run" --out "$out/$v-clearance.json"
done
python3 -B tools/j05_mask_dedup.py --cache "$SYN" --out "$out/synth" --apply
for fault in stream hand-points object-short object-long cancel second-hand; do
  python3 -B tools/j05_pipeline.py replay --cache "$out/synth/frames.jsonl" \
    --fault "$fault" --fault-at 1.5 --out "$out/synth-$fault"
done
```

## 读结果

- `j05_mask_dedup.py` 默认只审计。显式 `--apply` 时，仅对同类杯或瓶的唯一配对，要求检测框和掩膜各自的交集占较小面积至少 95%，掩膜 IoU 至少 0.70。保留高分项。跨类别、同分和多重竞争都保留。查看 `audit.jsonl` 的原始类别、配对指标和删除索引，核对 `summary.json` 的输入输出哈希与帧数。
- 分别查看两次回放的 `events.jsonl`、`tracks.jsonl` 和 `rejects.jsonl`。框距离与掩膜距离对应同一批帧，事件数不能相加。`DUPLICATE_HAND_BOX` 记录原流水线的手框去重，物体去重工具不更改手部输入。
- `j05_clearance.py` 在 `PLACE` 后寻找连续 0.4 秒的画面证据。要求目标身份有效，锚点最大位移不超过画幅对角线的 1%，所有可见手框离目标框至少 2% 对角线长度，且同一只手持续有至少 5 个有效关键点。`TRACKED_HAND_CLEAR` 表示原手 ID 连续且画面中已分开。原手跟丢后仅看到其他手离开时，最多记为 `VISIBLE_HANDS_CLEAR_UNCONFIRMED`。无可靠手部观测不能确认分离。以上结果均不足以证明物理松手或[任务完成](aerial-task.md)。
