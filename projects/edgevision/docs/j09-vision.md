# J09 · 机器人视频中的首次发现与计算预算

## 1　基线诊断

对照[端侧 AI 系统岗位](dji-audit.md)第 3 项调度和第 5 项自动评测，先量化减少检测造成的事件损失。使用 [DROID 开发集](j13-flow.md) 77 段、11,865 帧的[同批调度输出](j09-scheduling.md)。CPU、GPU 和内存不构成本轮离线 O1 的压力触发条件，不能把差异归因为负载调节。

| 策略 | 调用 YOLO | 杯瓶匹配 / 参考框 | 杯瓶匹配 / 输出框 | 类别重新出现时匹配 / 参考框 | 其中跳检帧 |
|---|---:|---:|---:|---:|---:|
| B0 逐帧 YOLOv8n FP16 参照 | 11,865 | 9,063/9,063 | 9,063/9,063 | 297/297 | 无 |
| B1 固定间隔 | 4,601 | 8,696/9,063 | 8,696/9,101 | 161/297 | 32/168 |
| B2 稳定目标光流 | 6,471 | 8,803/9,063 | 8,803/9,030 | 190/297 | 26/133 |
| O1 负载规则 | 7,875 | 8,852/9,063 | 8,852/8,970 | 185/297 | 0/112 |

**瓶颈**　O1 保留 97.67% 的参考杯瓶框，却只保留重新出现时的 62.29%。没有上次的同类框时，光流无法生成新类别。检测器短暂漏检、分数跨过阈值或类别切换均能形成这种事件。直接延续旧框也可能虚报。下一步试用上次检测的阈值附近响应，比较触发重检的代价和改善。

**定义**　按片内时间对齐，相同类别 IoU ≥ 0.5 从高到低一一匹配。第 0 帧不计首现，前一参考帧缺少某类、当前有时，计当前该类的全部框。杯和瓶共 284 帧、297 个框。这里的首现是相对于检测器的类别变化，不能代表新实例或人工标注召回。不同策略的跳检帧不同，跨组比较优先用共同的 297 个框。该指标不测任务完成率。

**方法来源**　[Detect or Track](https://www.microsoft.com/en-us/research/publication/detect-or-track-towards-cost-effective-video-object-detection-tracking/) 将逐帧选择检测或跟踪作为调度问题。本项目比较确定性规则，没有训练其调度网络，也不与论文跨数据集比精度。

**复算**　[按片计数](../evidence/2026-12-28/agreement/clips.csv)和[摘要](../evidence/2026-12-28/agreement/summary.json)只含匿名数值与校验信息。第一条命令不需要视频。第二条用已有输出重算匹配，校验映射、引擎标识、轨迹摘要、帧号和片内时间。

```bash
python3 -B tools/j09_verify_agreement.py evidence/2026-12-28/agreement
python3 -B tools/j09_agreement.py --ref "$B0" --run B1="$B1" --run B2="$B2" --run O1="$O1" --out "$NEW"
```

## 2　轻量感知的代价与收益

三组新增方案共享 YOLOv8n FP16、0.25 严格阈值和 0.7 同类 NMS。每片首尾和光流失效时检测。L 在 B2 的稳定轨迹策略上修复几何传播，G 加入杯、瓶、碗类分数门控，T 在 G 上将光流换为局部模板。规则写在 [j09_visual.py](../tools/j09_visual.py)，[合成单测](../tests/test_j09_motion.py)检查轨迹移动与边界。

- L 让下一次关联使用移动后的框，更新底边中心。只有真检测累计命中，间断后先检测。允许最多越界 2 px 且保留面积至少 95% 的框裁边。原程序只有返回框移动，下一次关联仍使用旧框。旧输出对检测和传播重新关联，不能据此证明在线 ID 连续性。
- G 从上一次 YOLO 输出中取三类各自的最大响应。任何一类落在 0.08 到 0.45，或上次检测丢失关注类别，下一帧重新检测。弱响应不会直接作为检测框。阈值是本轮经验选择。连续跳检最多两帧。
- T 用[归一化模板匹配](https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html)在中心小块周围搜索。低纹理、分数低、次峰太近或位移过大时整帧重检。与[稀疏光流](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)相比，该门槛保守，在本批输入上额外检测较多。

[同一批 77 段](../evidence/2026-12-28/vision/agree/summary.json)的 297 个首现框中，L、G、T 匹配 177、291、296 个。G 比 L 多执行 3,294 次推理，估算能量从 933.80 增至 1,344.11 J。T 执行 10,605 次检测，能量 1,459.50 J。匹配参照上升主要伴随更多重检。以下转用独立标注来检查业务效果。

### 目标物真实框的核对

采用 [InternRobotics RoboInter-Data](https://huggingface.co/datasets/InternRobotics/RoboInter-Data/tree/0208b79c34eca4d214cdb5d07f5ae0f7cc634340/Annotation_with_action_lerobotv21/lerobot_droid_anno)，按[上游标注定义](https://huggingface.co/datasets/InternRobotics/RoboInter-Data/blob/main/Annotation_with_action_lerobotv21/README.md)取 DROID 主视角每帧 Primary 操作物体框。固定 320×180、10 Hz。五段开发集 1,087 帧，九段本地确认集 1,982 帧，杯、瓶、碗各三段。按轨迹排除开发集同源视角，在看模型结果前选好对应分组。片段由任务和标注可用性筛选。类别由指令和抽帧人工映射。没有双人全帧可见性核查，不能算官方榜单或全场景检测 AP。

每帧取同类最佳框，IoU ≥ 0.5 计命中。无框计零。每段首命中等待、最长连漏、IoU ≥ 0.75、类别无关定位、分段与等权结果见[开发](../evidence/2026-12-28/vision/primary/summary.json)和[确认](../evidence/2026-12-28/vision/val9/summary.json)。其他目标缺少完整标注，不能当误检。仅传视频到 Jetson，标注留在主机端。所有方案逐片清状态。

| 方案 | 开发命中 / 1,087 | 确认命中 / 1,982 | 确认 IoU ≥ 0.75 | 确认检测调用 | 确认能量 J |
|---|---:|---:|---:|---:|---:|
| B0 | 233 | 292 | 251 | 1,982 | 270.36 |
| B1 | 219 | 298 | 251 | 744 | 119.48 |
| B2 | 229 | 291 | 256 | 1,178 | 171.92 |
| L | 229 | 282 | 248 | 1,148 | 166.99 |
| G | 233 | 291 | 250 | 1,566 | 216.76 |
| T | 233 | 291 | 250 | 1,745 | 235.74 |

**结论**　G 在开发组持平，确认组比 B0 少 1 帧，估算能量少 19.83%。固定间隔 B1 在确认组多 6 帧，但开发组少 14 帧。B0 在 9 段里有 3 段一次都没命中。所有方法确认组最长连续漏检均为 269 帧。调度不能填补检测器长期不认识目标的缺口。暂保留 B0 参照、B1 节能对照和 G 低漏检实验，不将 T 升为默认。单轮顺序跑，每组预热五次，服务时间从读帧到产生结果，能量按解码至片段处理结束的 VDD_IN 积分，排除加载和后续写盘。实际投递、跨组重复性及遮挡后的身份仍需另验。

### 重建与复算

[取数脚本](../tools/j13_robointer.py)锁定版本、分片范围和 SHA-256。遵守 [RoboInter 数据卡](https://huggingface.co/datasets/InternRobotics/RoboInter-Data/blob/0208b79c34eca4d214cdb5d07f5ae0f7cc634340/README.md)与 [DROID 条款](https://droid-dataset.github.io/)。本次仅作非商业研究，发布的逐帧统计没有视频和标注坐标。下列路径均为新输出。匿名视频目录仅包含按 MP4 摘要命名的文件，不传 meta 或 boxes。取数依赖 PyAV 和 PyArrow。

```bash
python3 -B tools/j09_verify_visual.py
python3 -B tools/j13_robointer.py --cache "$CACHE" --out "$SPLIT" --fetch --split confirm
# 将 SPLIT/videos 下各 MP4 按文件 SHA-256 重命名后另放到板上 CLIPS。
for m in B0 B1 B2 L G T; do
  python3 -B tools/j09_visual.py --engine "$M3" --clips "$CLIPS" --mode "$m" --out "$ROOT/$m"
done
# 将各结果目录回传，再在持有标注的机器上执行。
python3 -B tools/j09_object_score.py --source "$SPLIT" --run B0="$ROOT/B0" --run G="$ROOT/G" --out "$RESULT"
```

第一条命令从匿名 IoU、计数和电源采样重算指标，不重新推理。用前述 77 段开发集时另传 `--mapping` 和相应 320×192 视频，输出供 `j09_agreement.py` 对照。

## 3　把算力留给并发任务

对标[岗位第 4 项视觉算子和第 5 项接口测试](dji-audit.md)。发现九段确认集逐帧基线的平均预处理约 3.86 ms，含候选筛选的解码约 3.39 ms，TensorRT 和拷贝合计约 5.62 ms。优化 CPU 前后处理能为其他任务留出时间。原有 CUDA 代码另有实验，这里只改机器人回放实际使用的 CPU 路径。

- P 仍使用 OpenCV INTER_LINEAR，将 BGR 变 RGB、填边、按通道连续排列和除以 255 合入 [AArch64 NEON 实现](../src/j09_pack.cc)。输出独立分配，保留到消费者完成。
- D 用 [C++ 分块筛选](../src/j09_candidates.cc)替代全张量 NumPy argmax 和分离的范围检查。每块 1,200 个锚点，沿连续存储的类别行更新最优分数和索引，等分保留较早类别。验证范围包括未入选框，复用原排序、NMS 和坐标恢复。编译器记录候选内循环使用 16 字节向量。
- F 同时启用两者。U 为原实现。8 轮按 U、P、D、F、F、D、P、U 对称排序，复用同一 TensorRT 上下文，每轮预热 5 帧，各跑相同的 1,982 帧。服务时间从视频读帧到框解码，含拷贝，不含跟踪或排队。能量含片段开关、解码及结果缓存，不含加载与持久化。

| 方案 | 两轮服务 P95，ms | 两轮能量均值，J |
|---|---:|---:|
| U | 13.187 / 13.106 | 261.82 |
| P | 11.797 / 11.836 | 240.93 |
| D | 12.324 / 12.302 | 247.52 |
| F | 10.873 / 10.794 | 223.78 |

**F 的两轮 P95 平均值降低 17.60%，平均能量减少 14.53%。** [8 轮报告](../evidence/2026-12-28/native/summary.json)的逐帧最终检测列表 SHA-256 完全一致，覆盖类别、顺序、分数及坐标。只验证最终列表，没有核对全量原始张量。按每轮 292 个同类命中计，平均每命中一帧模块耗能约 0.897 → 0.766 J。没有宣称精度提升、在线 FPS 提升或 NPU/DSP 适配。重复次数有限。遇到检测差异回退 U。

```bash
g++ -std=c++17 -O3 -mcpu=native -fPIC -shared -Iinclude src/j09_candidates.cc src/j09_pack.cc -o libev_cpu.so
J09_PACK_LIB=./libev_cpu.so python3 -B tests/test_j09_pack.py
J09_CANDIDATES_LIB=./libev_cpu.so python3 -B tests/test_j09_candidates.py
python3 -B tools/j09_native_bench.py --clips "$CLIPS" --engine "$M3" --lib ./libev_cpu.so --out "$NEW"
python3 -B tools/j09_native_bench.py --verify evidence/2026-12-28/native
```

最后一条不需要 GPU。验证逐帧时长、积分窗口和所存输出摘要一致性，重做框差异须使用原视频。归档脚本摘要对应板上测量版本。跨主机复算时发现不同 Python 浮点累加产生约 1e-14 ms 的均值尾差，现仅对均值允许 1e-10 ms 内差异，分位数仍严格核对。

## 4. 可选视觉任务与深度图

[统一入口](../tools/j09_board.py)共用一帧彩色图和[已配准深度](j12-rgbd.md)，按配置请求目标检测、区域深度、相机运动、定位标志、姿态、手和实例分割。姿态、手和分割按需加载原有 J03/J04 引擎。没有手候选时不调用手关键点模型。不同输入源分开重置，原始图像和模型留在本地。

- [相机运动](../evidence/2026-12-28/visual/ego.json)用角点、稀疏光流、RANSAC 及补偿后的残差提出变化区域。两组合成片段 238 对图中心位移误差 P95 为 0.276 像素。静态背景误报帧 114 → 0 / 119，有前景的命中帧 30 → 119 / 119。这是受控合成平移验证，不能推断真实避障能力。
- [工位标志](../evidence/2026-12-28/visual/dock.json)用 ArUco 4×4 字典，允许 7 和 23。合成正样本 60 / 60 识别，负样本 0 / 160 误报。输出图像中心位置，尚未验证实物位姿和物理对接。
- 复测命令为 `python3 -B tools/j09_ego.py` 和 `python3 -B tools/j09_dock.py --cycles 20`，需 OpenCV ArUco。上述测试与机器人视频推理分开计数。

## 5. 让检测和深度按时交付

该对照的测量版本为 `89ac08b`。后续增加可选的 RGB 单目分支，本节未加载该分支。只实测 mixed 配置，不覆盖其他配置的时限保证、内存准入或热稳定性。

[机器人业务与视觉任务](robot-vision-use-cases.md)对应不同配置。这里在 Orin Nano 8 GB 上用 `mixed` 同时发起七类请求，检查按时率与代价。以 30 Hz 发布预解码的内存帧，测到进程内回调写入最新结果槽为止。需要低时延的使用方通过 `Board.step(..., publish=...)` 接收带源帧号的即时结果。等所有任务都返回会增加延迟。

- 逐帧检测和深度，运动每 2 帧，标志每 3 帧，姿态和手每 6 帧，分割每 12 帧。每个请求时限为一个自身周期。七项共用同一个线程，手关键点仅在有手候选时运行。
- 基线 burst 在同一帧集中执行到期项目。spread 优先交付逐帧结果，低频请求按时限排序，依据最近执行时长估计预算，必要时用周期内较新的帧，最后一帧强制执行。超过单帧预算的任务在空闲时提前执行。所有迟到都保留。
- 每批先跑 6 帧预热，后 5 帧中位耗时初始化估计。每批按 burst、spread、spread、burst 运行，分别做两批。同一输入八次的框、目标区域统计、有效像素数摘要一致。每帧查表验证整图的证据另见 [J12](j12-rgbd.md)。

| 来源和任务 | 集中执行每轮按时 | 错峰每轮按时 | 集中执行各轮 P95 | 错峰各轮 P95 |
|---|---:|---:|---:|---:|
| TUM 彩深 640×480，深度 | 21 / 24 | 24 / 24 | 52.67–53.33 ms | 14.90–17.56 ms |
| TUM 彩深，检测 | 22 / 24 | 24 / 24 | 50.78–51.42 ms | 12.77–15.76 ms |
| RoboReward DROID 320×192，检测 | 110 / 120 | 120 / 120 | 40.68–40.87 ms | 12.84–13.11 ms |
| DROID，分割 | 10 / 10 | 10 / 10 | 65.08–70.88 ms | 202.62–208.00 ms |

**代价**　分割请求响应变慢，仍在 400 ms 的实验时限内。按时和内容有效分开计数。DROID 这段只有彩色流，深度均为 `NO_SENSOR`，只测缺测返回。两段都没有手候选或工位标志，不能代表手关键点满负荷、识别准确率或标志识别率。两种策略允许低频任务采样不同的帧，姿态等结果可能改变。

输入用 TUM 的前 24 对和单个 DROID 片段的前 120 帧，后者从原视频加速回放。重复相同输入不增加独立场景数。预解码、预热、单进程，不包含相机、磁盘、ROS、串口或网络，不能由此推出整机持续 30 FPS。板上出现 TensorRT 引擎型号兼容提示及 ONNX Runtime 探测 DRM 失败警告，所测引擎走 TensorRT。须在目标设备重建、复测后部署。

[第一批 TUM](../evidence/2026-12-28/visual/slot-tum.json) · [第一批 DROID](../evidence/2026-12-28/visual/slot-droid.json) · [复测 TUM](../evidence/2026-12-28/visual/repeat-tum.json) · [复测 DROID](../evidence/2026-12-28/visual/repeat-droid.json)。第一批的 `j09_dock.py` 文件末尾多一个空行，复测用仓库版本。复算检查每个周期恰有一次交付、源帧在周期内、时钟和摘要。重跑需要设置 `VPOSE`、`VDET`、`VKPT`、`VSEGMENT` 四个现有 J03/J04 引擎路径，`CLIP` 的 SHA-256 必须与 DROID 报告中的 `source_sha256` 相同。

```bash
for f in evidence/2026-12-28/visual/{slot,repeat}-{tum,droid}.json; do
  python3 -B tools/j09_mixed.py --verify "$f"
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B tools/j09_mixed.py --engine "$M3" --lib libev_cpu.so --rgbd "$DATA/tum" --out "$NEW_TUM"
python3 -B tools/j09_mixed.py --engine "$M3" --lib libev_cpu.so --clip "$CLIP" --out "$NEW_RGB"
```
