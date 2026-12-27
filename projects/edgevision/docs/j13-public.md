# J13 · 公开机器人操作数据的板端实验

**最新进度**　下文为首轮实验。已按源编号找回关联片段，完成[第二轮 28 组、130 条任务对照](j13-droid28.md)，包含常驻推理、固定分数基线、换指令和短片对照。

**主实验用公开数据。** 用光轮智能学习图像与动作如何对齐，用 RoboReward 的 DROID 样本检查模型如何理解指令和进度。相机负责设备链路验证。本地 USB 摄像头、RK3588 的 IMX415、F407 与公开轨迹各有独立时间轴。无需个人拍摄机器人操作，也不需要为离线实验重做桌面标定。

## 数据、许可与样本范围

| 来源 | 固定版本 | 本轮使用 | 可验证的内容 |
|---|---|---|---|
| [光轮智能 LeIsaac Pick Orange](https://huggingface.co/datasets/LightwheelAI/leisaac-pick-orange) · Apache-2.0 | `fa6e0625d814352b8e6ee1c6d2482194e4da8ed3` | 训练集 episode 0，774 步 | [仿真示范](https://lightwheelai.github.io/leisaac/docs/getting_started/policy_support/)，正面、腕部、动作及关节状态 |
| [光轮智能 SO-101 Place Orange](https://huggingface.co/datasets/LightwheelAI/so101-place-orange) · Apache-2.0 | `ebea3aba25e0912073fd051e804ef26708c29af1` | 训练集 episode 0，677 步 | 同格式的一段操作，用于跨样例检查。未据此判断实物成功率 |
| [光轮智能 Double-Piper](https://huggingface.co/datasets/LightwheelAI/Lightwheel-Tasks-Double-Piper/blob/main/README.md) · Apache-2.0 | `35fe071fb4d0a66f9410513426607544e566bb8c` | 已查元数据，未做视频实验 | 130 个仿真任务、6,500 段、50 fps。后续检验双臂遮挡与视角变化。其 LeRobot v3 分片需另做按时间索引 |
| [teetone/RoboReward](https://huggingface.co/datasets/teetone/RoboReward/blob/main/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `469b9af76e8539e8d2ac553b081307738fd92ca5` | val / [DROID](https://droid-dataset.github.io/) 的 4 条源轨迹、7 个不同 MP4、9 个视频与任务组合 | 机器人真机视频及派生的改写指令、截短版本。保留原始 1–5 级参考值，不能把派生负例当作独立的实机失败 |

光轮两段都来自训练划分，仅做数据检查和探索。RoboReward 定向选择的验证样例是开发用例。只有输入和任务描述交给模型，选择样本的开发者看过标签。报告不声称独立测试集准确率。资源按各自许可使用，引用原仓库和作者。缩放、填边、抽帧、拼图及中文标题为本地处理。数据、日志、权重和嵌入媒体的 HTML 均不进入 Git。

## 实验一 · 记录时间对齐后，夹爪状态就和动作一致吗

[输入检查](../tools/j13_lerobot.py)逐帧解码两路 640×480、30 fps 视频。共 2,902 个视角帧，对应 1,451 行记录。核对视频时间戳、任务索引、帧号、6 维动作和 6 维状态。最大记录时间误差为 0.891 微秒，检查未测量硬件同步。

[关节对照](../tools/j13_joint_review.py)使用动作值 a[i] 和状态值 s[i+k] 的平均绝对误差。固定取 i 在 [8, N−8) 内，遍历 k 从 −8 到 +8。每个 k 的分母相同，结果沿用原数据单位。

| 夹爪 gripper.pos | 比较对数 | k=0 误差 | 最低误差 | 对应 k |
|---|---:|---:|---:|---:|
| LeIsaac | 758 | 0.984 | 0.879 | +1 帧 |
| SO-101 Place Orange | 661 | 2.682 | 1.579 | +4 帧 |

动作定义、控制更新顺序、响应过程、接触与跟踪误差都可能影响这个数。只用一段示范无法识别原因。后续按 episode 分组，分别比较运动段与静止段，先固定偏移再检查其他片段。不要把最优偏移换算成 MCU 或相机硬件延迟。

## 实验二 · 指令与时间证据

Jetson Orin Nano 8GB 上运行本地 Qwen3-VL-2B-Instruct，每次请求冷启动一个进程，输入为一张 768×384 图像。原片行号从 0 开始。终帧模式使用最后一张可呈现图，六帧模式取含首尾的等间隔六张图，重复终帧模式把最后一张图重复六次。后两组使用相同的提示和 3×2 布局。桥接只读匿名图像目录。保留解析失败、进程错误与模型明确拒答的区别。

| 输入 | 回答 / 总数 | 等级完全命中 / 总数 | 已答平均绝对误差 | 冷启动请求耗时中位数 |
|---|---:|---:|---:|---:|
| 终帧 | 9/9 | 3/9 | 1.11 | 9.18 s |
| 六帧拼图 | 8/9 | 1/9 | 1.75 | 9.18 s |
| 重复终帧拼图 | 3/9 | 0/9 | 2.33 | 9.29 s |

正式复跑共 27 次请求，20 个等级、7 次显式拒答、0 次运行错误。初次路径错误单列 [EV-J13-002](debugging_journal.md)。评分是离线进度判断。没有进行控制、微调或实时闭环。每次冷启动包含模型加载，耗时不能替代常驻推理时延。

- **同视频，换指令。** DROID 42218 的 2222、2369、2370 行视频 SHA-256 相同。蓝杯进银碗、移电缆、蓝杯进小罐的参考分为 5、1、3，终帧模型均给 3。六帧模型给 1、3、1。首要问题是检验对象和容器匹配。在这一组里，模型没有可靠地按目标改变评分。
- **同指令，换终点。** 2371、2372、2373 与完整 2222 行对应 13、37、85、120 张可呈现画面。按参考进度 1、2、4、5 排列，终帧给出 4、3、4、3，结果不单调。容器计数差异见 [EV-J13-001](debugging_journal.md)。
- **同布局，换时间内容。** 六帧与重复组覆盖率不同。重复画面会引入歧义，单帧与拼图还存在分辨率和提示差异。不能由这个小样本推出多帧普遍更差或更好。下一项对照使用等大小的目标局部图，分别测物体身份、容器匹配、最终空间关系与过程证据。

## 可复跑步骤

从 `projects/edgevision` 运行。Windows 本轮证据位于工作区 `EdgeVision-20261227/J13`。数据准备使用 Python、PyArrow、PyAV 19.1.0 和 Pillow。报告仅在新路径生成。核对原始文件时要使用下列冻结版本。

光轮两个数据集通过各自的 `https://huggingface.co/datasets/LightwheelAI/<dataset>/resolve/<revision>/` 下载 `meta/{info.json,episodes.jsonl,tasks.jsonl}`、`data/chunk-000/episode_000000.parquet`、`videos/chunk-000/observation.images.{front,wrist}/episode_000000.mp4`。保留相对路径及许可证。以下 shell 假设已将 ROOT 设置为专用证据目录。

```bash
python3 -B tools/j13_lerobot.py --root "$ROOT/leisaac-pick-orange" --episode 0 --out "$ROOT/leisaac-report.json"
python3 -B tools/j13_lerobot.py --root "$ROOT/so101-place-orange" --episode 0 --out "$ROOT/so101-report.json"
python3 -B tools/j13_joint_review.py --root "$ROOT" --out "$ROOT/Lightwheel.html"

for mode in last six repeat; do
  python3 -B tools/j13_roboreward.py --root "$ROOT" --layout "$mode" --fetch --out "$ROOT/$mode-v2"
done
python3 -B tools/j13_roboreward.py --root "$ROOT" --index --out "$ROOT/droid-groups.jsonl"
```

只把各组的 `blind/` 传到 Jetson。不要传参考分、原视频路径、原始文件名和解释。按[本机 J10 桥配置](j14-replay.md)设置 VLM，各组独立执行。把生成的 `jetson/` 放回对应模式目录再评分。

```bash
# Jetson，每次指定一个盲评目录 BLIND 与一个新的结果目录 RESULT
python3 -B tools/j13_vlm.py --blind "$BLIND" --vlm "$VLM" --out "$RESULT"
# 主机，三组结果均已传回
for mode in last six repeat; do
  p="$ROOT/$mode-v2"
  python3 -B tools/j13_ratings.py --reference "$p/reference.jsonl" \
    --predictions "$p/jetson/predictions.jsonl" --out "$p/scores.json"
done
python3 -B tools/j13_review.py --root "$ROOT" --out "$ROOT/DROID.html"
python3 -B -m unittest discover -s tests -p 'test_j13*.py'
```

[评分工具](../tools/j13_ratings.py)要求完整同 ID 集合，评分限定 1–5 整数或显式 UNKNOWN。报告附混淆矩阵、各档拒答和已答平均绝对误差。审阅页针对本轮 9 条样例设计，会核对输入、图像及输出绑定。板端本次匿名输入与请求日志在 `~/edgevision-evidence/perception/J14/J14-20261227-afqEB5/robot/` 的 `r2-*` 等目录，原生桥脚本在相邻 `robot-pilot2/tools`。

## 下一轮样本与学习目标

对 6,232 行 val 元数据按 DROID 路径和独立词 cup、bottle、mug 检索，得到 85 条、32 个源编号。剔除本轮涉及的 4 个源编号后，还有 28 组 71 条匹配行。这个关键词集合会漏掉同轨迹中不含关键词的改写指令，需按源编号找回关联样本，再按视频摘要检查重复。未运行的 71 行不能计作实验结果。

1. 冻结当前基线后再扩大开发集。只在开发组选择提示与阈值。保留官方测试划分，避免同源片段跨组，分开报告每组和每条结果。
2. 比较整帧、局部物体和夹爪状态可用时的组合，手部 21 点模型继续用于人手回归。RoboReward 与光轮数据没有逐样本对应关系，不能把一个来源的关节量附到另一个来源的视频。
3. 需要原始多视角、动作和相机参数时优先使用 [DROID 原始数据](https://droid-dataset.github.io/droid/the-droid-dataset.html)。需要受控双臂任务再扩展 Double-Piper。每次新增来源先核对许可、版本与可用标注。
