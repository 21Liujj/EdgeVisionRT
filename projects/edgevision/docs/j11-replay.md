# J11 · 用 J05 轨迹复算任务

在 `projects/edgevision` 下运行。[适配器](../tools/j11_replay.py)把单次任务的初始标注、接触区间与 J05 的逐帧观测对齐，再调用 [J11 四态规则](j11-task-baseline.md)。输出目录须为新目录。回放不打开相机，不调用模型，不控制执行器。

## 无设备演示

```bash
python3 -B tools/j11_replay.py --demo --out replay_j11_demo
python3 -B tests/test_j11_replay.py -v
```

演示只用标准库。每组生成两只杯子和一只手的合成轨迹、手写的 J05 放置事件、指令与模拟桌面。程序先用 `j05_clearance.run` 从轨迹和事件重算分离报告，再走与普通文件相同的适配和判定路径。事件并非由检测模型或 J05 状态机预测。五组结果保存在 `summary.json`，任一状态与预期不符时命令返回非零。

|子目录|场景|预期状态|关键证据|
|---|---|---|---|
|`correct`|指定杯子到红区|COMPLETED|起点在左、目标持续可见、原手移开、终点稳定|
|`wrong_object`|另一只杯子到红区|NOT_COMPLETED|指定杯子仍在左侧，操作已结束|
|`held`|出现 PLACE，但手还握着杯子|UNKNOWN|手框仍贴近杯子，未观察到操作结束|
|`occluded`|运输中目标被挡|UNKNOWN|第 3 帧目标不可见，拒绝补接身份|
|`cancelled`|操作者取消|CANCELLED|明确取消优先，忽略迟到的完成证据|

单独复算一组并检查生成的任务输入。

```bash
d=replay_j11_demo/correct
python3 -B tools/j11_replay.py --tracks "$d/tracks.jsonl" --clearance "$d/clearance.json" \
  --instruction "$d/instruction.json" --calibration "$d/desk.json" --out replay_j11_correct
python3 -B tools/j11_task.py --clearance "$d/clearance.json" --task replay_j11_correct/task.json
```

## 实拍回放

```bash
python3 -B tools/j11_replay.py --tracks RUN/tracks.jsonl --clearance RUN/clearance.json --out replay_j11_review
```

替换 `RUN` 为同轮 J05 输入所在目录。只有轨迹和分离报告时，输出 `UNKNOWN / MISSING_TASK_EVIDENCE`，保留事件 ID、两路分离状态、缺失字段和轨迹哈希核对结果。[实拍单瓶片段](j05-real-replay.md)中原手 h3 与后续可见手 h6 不同，且缺少独立目标标注和红区。不能用瓶身颜色、放置帧或片尾时间替代这些证据。只抽取几行轨迹时，`tracks_sha256_match` 为假，不能拿这个子集代替原轨迹判定。

已有独立标注和有效 J02 标定时可指定完整输入。

```bash
python3 -B tools/j11_replay.py --tracks RUN/tracks.jsonl --clearance RUN/clearance.json \
  --instruction instruction.json --calibration desk.json --intrinsics calibration.yaml --out replay_j11_task
```

用演示生成的 `instruction.json` 对照下表。实拍须重新标注，不能照搬演示值。

|字段|来源与要求|
|---|---|
|`session`、`generation`、`first_frame`、`last_frame`|事前选定的任务会话、相机代次与含起止帧的区间。按文件原顺序检查，不跨重连拼接。|
|`target_candidates`、`class_id`|从初始画面按指令独立确认候选轨迹及类别。只有单个正整数 ID 且逐帧类别一致才能判定。|
|`geometry`|预选 `mask` 或 `box`。程序按会话、代次、目标和帧区间引用唯一匹配的 PLACE，禁止双路投票。|
|`left_mm`、`red_mm`|事前冻结的桌面矩形 `[xmin,ymin,xmax,ymax]`，单位毫米。|
|`on_plane_ranges`|独立确认目标锚点接触桌面的闭区间列表，如 `[[1,2],[5,11]]`。区间外仅跟踪身份，毫米坐标留空。|
|`calibration_valid`、`mode`|确认本轮机位和映射有效，提供采集时记录的完整相机模式。实拍模式须与内参和桌面标定一致。|
|`operation_ended`、`cancelled`、`decision_t_s`|操作结束观测、明确取消、同一回放时间轴的判定秒数。文件读完不会自动触发结束。|

真实映射需要 OpenCV、NumPy 和仓库中的 `j02_calibrate.py`、`yolo_reference.py`。使用 J02 的 `locate` 对原始像素先去畸变，再核对有效区域并投影。演示的 `synthetic_identity` 只允许用于 `synthetic-j11-` 开头的合成会话，未测量物理精度。标准库测试用替身检查 J02 调用和拒绝原因透传。

## 结果与边界

- `decision.json` 包含 `status`、`reason`、`evidence` 和 `input_sha256`。接入端以此文件为准。只有 `COMPLETED` 表示证据满足当前规则，二维分离无法证明物理松手。
- `task.json` 保存生成的规则输入。适配器无法安全构建输入或发现手又返回时写入 `null`，具体原因见决策文件。显式取消只需保留取消标志。
- 适配器核对 `clearance.json` 记录的原始轨迹 SHA-256。身份冲突、检测被多目标共用、帧缺失、相机重连和证据过期都阻止完成。报告只给出首次分离窗，适配器额外核对原手从放置到结束持续可见，分离开始后所有手框都须保持距离。
- 无设备演示用于检查业务规则。它不衡量实拍准确率、蓝标识别能力、J05 事件检出率或板端延迟。
