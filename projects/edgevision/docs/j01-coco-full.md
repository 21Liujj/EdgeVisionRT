# J01 · YOLOv8n 在 COCO val2017 的全量基线

**本板复现到公开值的一位小数。** Jetson Orin Nano 8GB 运行 M3 冻结的 TensorRT FP16 引擎，5,000 张图的 bbox AP50–95 为 37.333%。[Ultralytics 发布的 YOLOv8n 640](https://docs.ultralytics.com/models/yolov8) 为 37.3%。不把小数位的差距当作超越。官方模型和本地旧导出件的权重来源、评测实现与运行环境未逐项证明相同。此指标只评通用类别的单图检测。

| 评测范围 | AP50–95 | AP50 | AP75 | 小目标 AP | 杯 AP | 瓶 AP |
|---|---:|---:|---:|---:|---:|---:|
| COCO val2017 全量 FP16 | 37.33 | 52.57 | 40.49 | 18.72 | 34.70 | 30.58 |

[结果、80 类分数和输入哈希](../evidence/2026-12-27/coco-full.json)采用 0–1 存储，表格乘 100。[PTQ 子集](j01-ptq.md)是另一项对照。部分验证图用于校准的 INT8 候选没有全量独立成绩。下一次量化改用与验证集隔离的校准集，如 COCO train2017 的冻结子集，并对比同一套全量输入。优先查小物体的尺寸、置信度漂移与 NMS 丢框，再看[机器人任务视频](j13-linked.md)中的遮挡和误触发。

## 复现

[公开数据划分](https://docs.ultralytics.com/datasets/detect/coco)在本机按 `$COCO/val2017/*.jpg`、`$COCO/annotations/instances_val2017.json` 放置。先核对[模型契约](m3-model.md)及原引擎 SHA-256。TensorRT 10.3、CUDA 12.6、OpenCV 4.10.0、pycocotools 2.0.11。

```bash
cd projects/edgevision
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
run=$(mktemp -d)
python3 -B tools/j01_coco_full.py --root "$COCO" --model "$FP16" --out "$run/full"
python3 -B tools/j01_coco_score.py --root "$COCO" --run "$run/full" --chunk 10
```

1. 按编号升序读 5,000 张图，核对原图尺寸。RGB、居中 letterbox 至 640×640、填充值 114，固定 batch 1。对各图 CHW uint8 的 SHA-256 二进制摘要按序拼接后再计算总摘要。
2. 复用 [M3 独立解码器](../tools/yolo_reference.py)，保留分数大于 0.001 的多标签候选，按类做 IoU 0.7 的 NMS，每图至多 300 框。输出 882,418 个候选框。显示用的 0.25 阈值不参与 AP 计算。
3. [评分程序](../tools/j01_coco_score.py)核对输入、标注、预测摘要、图像 ID 和候选总数。按 10 类一组用 pycocotools 的 COCOeval 评测全部图片，保持按类匹配与默认 maxDets，按类别轴合并 precision 和 recall 后调用 summarize。独立复核 80 个类别 AP 的均值与总 AP 一致。
4. 该流程含文件读取、Python 后处理、校验和写盘。它用于复算精度，不能从总时长推算在线 FPS。另列[同板单流时延](j01-ptq.md)。

## 只改变提交方式 · CUDA Graph

基线每次提交一串 GPU 操作。静态输入允许 [CUDA Graph 捕获与重放](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html)，减少逐次提交开销。保持同一 Jetson、同一旧版 FP16 引擎、batch 1、相同内存传输配置与固定输入 18380。交错执行 AB、BA、AB。三次 Graph 日志均显示成功捕获。

| 每个条件取 3 轮统计量的中位数 | 普通提交 | CUDA Graph |
|---|---:|---:|
| 主机 Enqueue P50，ms | 1.28796 | 0.00610 |
| GPU 计算 P50，ms | 3.98682 | 3.53906 |
| 含输入输出拷贝的 Latency P95，ms | 4.49023 | 4.04480 |
| 单流吞吐，请求/秒 | 250.340 | 282.068 |

**引擎吞吐提高 12.67%，推理延迟 P95 降低 9.92%。** 这能减少单次推理占用的时间。采集、排队、解码、NMS、VLM 干扰和功耗没有包含在内。不同阶段有重叠，不能把 Enqueue 直接加到 GPU 时间。两版各三次导出的固定输入结果文件 SHA-256 相同，尚未在图重放路径复跑 5,000 张精度。不能把这项实验写成整机帧率改善或模型精度提升。先保留生产默认路径，验证切帧、地址复用、错误恢复与并发后再集成。

[六次测量](../evidence/2026-12-27/graph.json)的 quantiles 依次是 P50、P95、P99。Enqueue 取原始日志的 enqueue_median_ms，避免导出时间戳相减损失精度。以下命令使用[逐层实验](j01-ptq.md)中的同一份预处理张量，输入 SHA-256 为 `a24f7f3ed4843244b9645fdfb6417ae98682ec434cff0219b7e9b37f2f5a345d`。

```bash
cd "$(mktemp -d)"
for tag in base1 graph1 graph2 base2 base3 graph3; do
  option=''
  case "$tag" in graph*) option=--useCudaGraph ;; esac
  /usr/src/tensorrt/bin/trtexec --loadEngine="$FP16" --loadInputs="images:$INPUT" \
    --warmUp=1000 --duration=3 --iterations=100 --infStreams=1 $option \
    --exportTimes="$tag.json" --exportOutput="$tag-output.json" > "$tag.log" 2>&1 || exit 1
done
sha256sum *-output.json
grep -E 'Enqueue Time: min|Throughput:|Successfully captured' *.log
```
