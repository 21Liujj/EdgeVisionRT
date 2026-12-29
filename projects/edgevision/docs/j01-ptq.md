# J01 · YOLOv8n 的 INT8 训练后量化实测

12 月 30 日补做[单层改写、重建对照和逐目标复算](j01-dfl.md)。重建本身会改变分类分数。比较同晚新引擎，积分卷积恢复为 FP16 后框 AP 增 0.550 个百分点，固定工作点命中仍为 652/1,361。

2026-12-27，Jetson Orin Nano 8GB，MAXN_SUPER，TensorRT 10.3，CUDA 12.6。

**保留 M3 的 FP16 引擎。** 混合精度引擎从 9,028,900 缩至 6,041,548 字节，文件小了 33.09%。同一批 168 张图片的检测 AP 下降 2.59 个百分点，单流 GPU 计算时间 P50 增加 2.50%。文件大小不能代表运行时显存或功耗。候选引擎单独保存，未替换基线。

## 质量与输入

[汇总及输入 ID](../evidence/2026-12-27/ptq/metrics.json)记录了模型、标注、引擎和诊断输入的 SHA-256。M3 的 200 张 COCO 图保留原有 20 张固定探针，从其余 180 张按 `u8_sha256` 升序取前 32 张校准。剩余 168 张含固定探针，只与本次校准集隔离。以下均用同一份框标注和解码器，类别分数大于 0.001，多标签候选，同类 NMS 的 IoU 阈值为 0.7。数值按 COCO bbox 指标乘 100，不能外推到完整 COCO 验证集。

| 运行路径 | AP | AP50 | AP75 |
|---|---:|---:|---:|
| ORT CPU，原始 FP32 opset 12 | 38.67 | 55.29 | 41.67 |
| ORT CPU，转换后 FP32 opset 13 | 38.67 | 55.29 | 41.67 |
| ORT CPU，opset 13 QDQ | 36.49 | 52.41 | 39.31 |
| TensorRT，已有 FP16 | 38.66 | 55.31 | 41.71 |
| TensorRT，INT8 + FP16 | 36.07 | 52.14 | 38.86 |

转换前后 168/168 份原始输出哈希一致。在同一 ORT 路径加入 QDQ 后，AP 已下降 2.18 个百分点。部署引擎间的差值还包含后端实现和精度选择的影响。仅对 Conv 做 MinMax 静态量化，权重按通道，权重和激活均为对称有符号 INT8，偏置保留浮点。[EV-J01-005](debugging_journal.md#ev-j01-005) 记录了两次导入失败与兼容处理。

## 单图误差和机器人画面

COCO 18380 的 `images` 输入为 1×3×640×640、小端 FP32。用 ORT CPU 禁用图优化，对照 float13 和 QDQ。[逐张量记录](../evidence/2026-12-27/ptq/tensors.csv)覆盖 243 个参考节点中的 234 个，共 243 份浮点输出，另跳过 9 个非浮点输出。64 个卷积均取对应的反量化后输出。

- 卷积输出中，索引 14 的 `/model.2/m.0/cv2/conv/Conv` 信噪比最低，为 11.33 dB。这里含前序误差，单张图不能确认该层是 AP 损失的原因。
- `output0` 混合了框坐标和类别分数，整体余弦相似度 0.999632。单看分类支路 `/model.22/Sigmoid`，绝对误差 P99 为 0.000208，最大值却达 0.58718。应另查阈值附近的候选。此处未采整数码，无法报告真实饱和率。指标定义见[张量误差说明](j01-tensor-error.md)。

[机器人画面对照](../evidence/2026-12-27/ptq/droid.csv)取 [RoboReward 验证集的 DROID 扩展组](j13-droid28.md) 77 张去重终帧。每张图各跑两份引擎，按最高分单类别、分数大于 0.25 和同类 NMS 后是否出现该类计数。

| 类别 | 两者都有 | 两者都无 | 仅 FP16 | 仅混合精度 |
|---|---:|---:|---:|---:|
| 杯 | 23 | 50 | 3 | 1 |
| 瓶 | 15 | 61 | 1 | 0 |

例如验证集第 2494 行（从 0 计，轨迹 71671，JPEG 摘要前缀 `dc0de0c094a1ff5d`），咖啡机下方白杯附近的类别峰值从 0.40356 降至 0.23529。峰值处的获胜类别均为杯，框中心从 (378.9, 224.5) 移到 (379.2, 225.8)，但候选低于显示阈值，杯框从 1 个变为 0 个。两侧分别取峰值，未做跨引擎实例匹配。这里没有框真值，只能确认输出分歧，不能判为漏检，也不能据此评估任务完成率。

## 性能与下一项对照

A 为[FP16](../evidence/2026-12-27/ptq/b16/summary.json)，B 为[混合精度](../evidence/2026-12-27/ptq/q8/summary.json)。固定 18380，按 AB、BA、AB 交错，每次单流，逐层分析另跑。下表先在每轮按最近秩取分位数，再取三轮中位数。总计时样本只用于说明规模。

| 引擎 | 计时样本 | GPU 计算 P50 / P95 / P99（ms） | 含传输延迟 P50 / P95 / P99（ms） |
|---|---:|---|---|
| A | 2,264 | 3.982 / 3.990 / 3.993 | 4.469 / 4.478 / 4.483 |
| B | 2,206 | 4.082 / 4.091 / 4.094 | 4.514 / 4.524 / 4.529 |

三轮 B 的计算 P50 均高于 A。[候选层表](../evidence/2026-12-27/ptq/q8/layers.csv)的 61 个 `Reformat` 条目占逐层分析时间 27.58%–27.86%。耗时最大的单项是 FP32 输入输出的 DFL Softmax，三轮平均耗时的中位数为 0.460 ms。[旧引擎层表](../evidence/2026-12-27/ptq/b16/layers.csv)只有名称，没有同口径的层类型。不能用名称中含 `Reformatting` 的比例作对照，也不能把全部差值归因于格式转换。融合后的引擎层与 ONNX 算子没有一一对应关系。

下一项先固定输入和构建参数，用相同详细度重建 FP16 对照，再单独测试对低信噪比卷积保留浮点。每次复查 AP、杯瓶分歧及格式转换耗时。本轮未做 QAT，也未验证包含采集、预处理、后处理的真实多路 30 fps。

## 在 Jetson 复跑

从 `projects/edgevision` 执行。需 ONNX 1.17.0、ORT 1.23.2、NumPy 1.26.4、OpenCV、pycocotools、TensorRT Python 和 `trtexec`。下列变量使用已有输入的绝对路径。新建独立目录，保留每次运行结果。先对照汇总中的哈希确认输入版本。

```bash
set -eu
: "${MODEL:?M3 原始 ONNX}" "${CORPUS:?含 input-manifest.json 和 corpus 的目录}"
: "${TRUTH:?COCO instances 标注}" "${FP16:?已有 M3 FP16 engine}" "${FRAMES:?last-d28/blind 目录}"
run=$(mktemp -d)
echo "$run"
python3 -B tools/j01_ptq.py --model "$MODEL" --corpus "$CORPUS" --out "$run/ptq"
fp="$run/ptq/float13.onnx"
dq="$run/ptq/conv-qdq.onnx"
mix="$run/mixed.engine"
pin="$run/pinned-18380.f32"
python3 -B - "$CORPUS" "$pin" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "tools")
from j01_ptq import image, split
root = Path(sys.argv[1])
item = next(r for r in split(root)[1] if r["image_id"] == 18380)
Path(sys.argv[2]).write_bytes(image(root, item).astype("<f4").tobytes())
PY
trtexec --onnx="$dq" --int8 --fp16 --saveEngine="$mix" --skipInference \
  --profilingVerbosity=detailed --memPoolSize=workspace:1024
python3 -B tools/j01_ptq_tensors.py --reference "$fp" --candidate "$dq" --input "$pin" --out "$run/tensors.json"
evaluate() {
  python3 -B tools/j01_ptq_eval.py --model "$1" --corpus "$CORPUS" --truth "$TRUTH" --out "$run/$2"
}
evaluate "$MODEL" float12
evaluate "$fp" float13
evaluate "$dq" qdq
evaluate "$FP16" fp16
evaluate "$mix" mixed
python3 -B tools/j01_robot_agreement.py --frames "$FRAMES" --reference "$FP16" --candidate "$mix" --out "$run/robot.json"
mkdir "$run/raw-b16" "$run/raw-q8"
profile_engine() {
  dir="$run/raw-$1"
  trtexec --loadEngine="$2" --loadInputs="images:$pin" --warmUp=1000 --duration=3 --iterations=100 \
    --infStreams=1 --separateProfileRun --exportProfile="$dir/profile-$3.json" \
    --exportTimes="$dir/times-$3.json" --exportLayerInfo="$dir/layers-$3.json"
}
profile_engine b16 "$FP16" 1
profile_engine q8 "$mix" 1
profile_engine q8 "$mix" 2
profile_engine b16 "$FP16" 2
profile_engine b16 "$FP16" 3
profile_engine q8 "$mix" 3
for key in b16 q8; do
  python3 -B tools/j01_engine_profile.py "$run/raw-$key" "$run/$key"
done
```

[量化脚本](../tools/j01_ptq.py)保存分组清单。[质量评测](../tools/j01_ptq_eval.py)的每份 `run.json` 含 168 个输出哈希与 AP。[张量诊断](../tools/j01_ptq_tensors.py)和[终帧对照](../tools/j01_robot_agreement.py)分别输出 JSON，归档 CSV 由这些结果整理。[性能汇总](../tools/j01_engine_profile.py)读取各轮三类原始导出，生成层表和分位数。
