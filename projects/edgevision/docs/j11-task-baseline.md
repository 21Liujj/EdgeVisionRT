# J11 · 从手物事件判断一次移动任务

本工具离线核对[从左侧把指定目标移入红区](aerial-task.md)的证据。调用方须提供目标身份、桌面坐标和操作结束的观测。工具不会从瓶子颜色推断蓝色标签，也不会从 `PLACE` 推断松手。

## 复算

在 `projects/edgevision` 下运行，只依赖 Python 标准库。下面的首条命令使用本地留存的[单瓶实拍回放](j05-real-replay.md)报告，文件路径可按实际位置替换。

```bash
python3 -B tools/j11_task.py --clearance ../../../EdgeVision-20261227/J05/clearance.json
python3 -B tests/test_j11_task.py -v
python3 -B tools/j11_task.py --clearance clearance.json --task task.json --out decision.json
```

实拍报告中框和掩膜两路引用同一个放置事件，均为 `VISIBLE_HANDS_CLEAR_UNCONFIRMED`。单独输入该报告得到 `UNKNOWN / MISSING_TASK_EVIDENCE`，保留事件引用。片段没有提供任务所需的蓝标目标和红区证据。不能据此计算任务成功率。

第三条命令适用于已有完整输入的片段。`--out` 可省略，指定时只写新文件。输出含状态、原因、证据和输入 SHA-256。完整合成正例见 [fixture()](../tests/test_j11_task.py)。

## 输入约定

|`task.json` 字段|含义|
|---|---|
|`session`、`generation`|当前任务的会话和相机代次。全片须一致。|
|`target_candidates`|根据指令及起始画面独立确认的候选轨迹 ID 列表，唯一正整数才可判定。|
|`left_mm`、`red_mm`|事前固定的桌面矩形，格式为 `[xmin,ymin,xmax,ymax]`，含边界。此基线要求起区完全在红区左侧。|
|`calibration_valid`|确认全片机位和映射有效。仅对桌面接触点提供毫米坐标。|
|`frames`|按时间排序的目标逐帧记录，包含起始画面和操作结束后的稳定窗口。|
|`geometry`、`place_event_id`|预先选定 `box` 或 `mask`，从同轮 J05 结果引用对应放置事件。两路不得相加或择优。|
|`operation_ended`、`cancelled`、`decision_t_s`|本轮操作是否已观察到结束、是否被操作者取消、同一回放时间轴上的判定时刻（秒）。操作结束由外部观测给出。|

每帧须有 `session`、`generation`、`frame_id`、`t_s`、`track_id`、`visible`、`confirmed`、`identity`、`conflicted` 和 `anchor_mm`。调用方从对应轨迹取值并核对平面接触。有效锚点为 `[x,y]`。拿起运输时可显式传 `null`，仍须保证身份可跟踪。帧号必须连续，时间严格递增，间隔最多 0.15 秒。

## 四种结果

- **CANCELLED**　明确取消优先，忽略迟到的完成证据。
- **UNKNOWN**　证据不足、机位或代次变化、身份不明、过期、未稳定或原手分离未确认。尚未观察到结束时原因是 `OPERATION_NOT_ENDED`，统计时与终态拒答分列。
- **NOT_COMPLETED**　已观察到操作结束，目标身份和起止位置可靠，终态稳定，但起点不在左侧或终点在红区外。覆盖拿错物体、只经过红区等情况。
- **COMPLETED**　同一目标从左侧到达红区，终态稳定，匹配唯一的 `TRACKED_HAND_CLEAR` 观测。原手须在可靠 ID 列表中，放置与分离窗口须对齐相同会话、代次、目标、帧号和时间。分离开始至终帧，目标须持续稳定在红区。

本版要求终帧和分离窗尾相对判定时刻均不超过 0.25 秒，终态稳定及原手分离各持续至少 0.4 秒。稳定窗内锚点到终点的距离最多 5 毫米。这些数值是可复测的基线设定，尚未在独立实拍集上验收。工具检查输入的一致性，物理松手和人工标签质量仍需独立核验。
