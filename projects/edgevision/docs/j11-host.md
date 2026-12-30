# J11 · 在主机复核任务完成判断

[主机三组模型结果与六轮视觉编码实验](j10-host.md) · [环境与版本](host-5070.md)

**先固定视频与指令，再查模型有没有把做错的任务也判成完成。** 这里沿用 [J13 的 28 组 DROID](j13-droid28.md) 开发样本。130 行中只有 21 个真完成。模型一律不给 5 分也能做到零误报，因此必须同时报告完成召回、误报和拒答。

## 哪些可以比较

| 核对项 | 本次主机结果 |
|---|---|
| [原始材料](../evidence/2026-12-30/j11-host-prepare.json) | 固定验证集，28 个来源组、77 个不同视频、130 行任务。27,696,911 字节 MP4 全部匹配上游 LFS SHA-256。 |
| 六帧输入 | 按实际显示帧等距抽样，保留 17 条末尾时间缺口记录。每段视频只用一张 768 × 384 拼图，换指令不换图。 |
| 与历史的差异 | 本次清单摘要以 `95eeff5b` 开头，历史以 `732a003d` 开头。任务、历史视频摘要前缀、帧数、分组与等级核对一致。仅凭旧摘要无法确定差异来自哪些帧。 |
| [历史审计](../evidence/2026-12-30/j11-host-audit.json) | 复算旧评分，六帧答了 107/130，等级命中 25/130，完成 0/21，误报 0/109。终帧与六帧共同作答 87 行，来自 25 个源组。 |

旧分数只能作同任务参考。比较模型改动时，基线和改动版都读取同一份新清单。将来比较 Jetson 与主机，须向 Jetson 传同一份 `blind/` 后重新推理。这个固定子集已用于开发，不能当独立留出集。

## 重建输入

在 `projects/edgevision` 运行。使用独立环境，准备输入需要 PyAV 19.1.0、Pillow 13.0.0。审计和计分仅用 Python 标准库及本仓库工具。将 `DATA` 和 `WORK` 分别指向仓库外缓存及新的实验目录。首次下载只访问固定版本的元数据、目录和选中视频。已有缓存时去掉 `--fetch` 即可离线运行。

```bash
python3 -B tools/j11_host.py prepare --fetch \
  --metadata "$DATA/rr-val.jsonl" --cache "$DATA" \
  --bundle "$WORK/six-d28" --out "$WORK/prepare.json"
python3 -B tools/j11_host.py audit \
  --bundle "$WORK/six-d28" --out "$WORK/audit.json"
```

`source.jsonl` 和 `reference.jsonl` 留在评分侧。J10 只读取 `$WORK/six-d28/blind/` 下的图片和 `inputs.jsonl`。一行只有匿名 ID、任务、图像摘要和布局。解码选帧沿用 [J13 生成器](../tools/j13_roboreward.py)。输出 JSONL 统一用 LF。模型读取前后都应记录输入摘要。

## 核对 J10 并评分

每个运行目录必须有 `run.json`、`predictions.jsonl` 和 `audit.jsonl`。用 [J10 主机推理工具](../tools/j10_host.py) 完整跑 130 行。限条摸底产生的结果不能参加正式评分。先对基线评分，再用它做同输入对照。

```bash
python3 -B tools/j11_host.py score --bundle "$WORK/six-d28" \
  --run "$BASE_RUN" --out "$WORK/base-score.json"
python3 -B tools/j11_host.py score --bundle "$WORK/six-d28" \
  --run "$NEW_RUN" --control-run "$BASE_RUN" --out "$WORK/new-score.json"
python3 -B tests/test_j11_host.py
```

- 评分先核对 77 张图的摘要与同视频同图约束，再核对任务全集、运行条数、输入、预测和审计文件的摘要。原始回答与结束标记必须能复原预测和状态。未生成结束标记记为无效，不能把截断的数字当作评分。
- `host_run` 区分有效、明确拒答、格式无效或截断。后两者都记 `UNKNOWN`，算入总分母。读 `methods.host` 时先看 `tp/positives` 和 `fp/negatives`，再看覆盖率和精确等级。
- `paired.host_control` 只对两次都回答的任务计算误差，同时报告按源组等权的误差、纠正数、改错数和转为未知数。分别核对同视频换指令 43 对、同指令截短 34 对。两类对照齐全的真完成只有 19 个。配对共享源轨迹，不能把 77 对当作 77 次独立验证。
- 输入或绑定校验失败时单独保留失败目录，新建目录重跑。只有真实新推理结果能更新模型验收。本流程不向执行器发送信号。

数据来自 [teetone / RoboReward 验证集](https://huggingface.co/datasets/teetone/RoboReward/tree/469b9af76e8539e8d2ac553b081307738fd92ca5/val/droid) 的 [DROID](https://droid-dataset.github.io/) 子集，沿用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。筛选、六帧拼图和统计方法见[首轮说明](j13-public.md)与[完成漏检审计](j11-completion-audit.md)。Git 仅保存代码和汇总。
