# J12 · 公开 RGB-D 区域深度回放

[回放工具](../tools/j12_rgbd.py)读取已配准的 640×480 彩色图与单通道 uint16 深度图。两组共 35 帧的中心区域均有效，逐帧通过独立排序复算。复算验证取值与单位换算，实际测距误差仍需独立距离真值。

| 公开样本 | 取样与单位 | 结果 |
|---|---|---|
| [TUM Freiburg1 desk 原包](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz) | 按时间差从小到大一对一配对，要求小于 20 ms。按深度时间取前 30 对，实际相差 9.204–14.617 ms。[每米 5,000 个单位](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) | [30 帧报告](../evidence/2026-12-28/visual/tum.json) |
| [Open3D Redwood 原包](https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip) | 按 `rgbd.match` 读取全部 5 对。[原始单位为毫米](https://www.open3d.org/docs/release/tutorial/geometry/rgbd_image.html#redwood-dataset) | [5 帧报告](../evidence/2026-12-28/visual/redwood.json) |

## 复跑

从 `projects/edgevision/` 执行，需要 NumPy 和 OpenCV。将两个原包放到仓库外的 `$DATA` 目录。首次解包时核对原包 SHA-256，回放时核对图像和配对清单。已有解包目录可跳过 `prepare`，每次使用新的报告文件名。

```bash
python3 -B tests/test_j12_rgbd.py
python3 -B tools/j12_rgbd.py prepare --archive "$DATA/rgbd_dataset_freiburg1_desk.tgz" --out "$DATA/tum"
python3 -B tools/j12_rgbd.py prepare --archive "$DATA/SampleRedwoodRGBDImages.zip" --out "$DATA/redwood"
python3 -B tools/j12_rgbd.py run --root "$DATA/tum" --out "$DATA/tum.json"
python3 -B tools/j12_rgbd.py run --root "$DATA/redwood" --out "$DATA/redwood.json"
```

## 读数与拒绝条件

默认取图像中心宽、高各四分之一的区域，等价于 `--roi 240 180 400 300`，右、下边界不含在内。剔除 0 和 65535 后，有效像素占比为 `valid_ratio`。有效率不足 50%、区域越界、帧号未递增或深度输入无效时，`valid=false`，两个深度字段均为空，不沿用旧值。

`depth_m` 为区域深度中位数，可用于检查抓取候选附近的工作距离。`near_m` 为按最近秩计算的第 10 百分位，可提示近处遮挡。两者均为沿相机光轴的深度，区域混入桌面或夹爪会改变读数。单目 RGB 无法直接复用这一米制换算。实机抓取或避障还需核验传感器配准、时间同步和机器人坐标变换。

## 在 Jetson 上把同一帧的框与深度图关联

[统一调度器](../tools/j09_board.py)的工位、移动、人体、混合与目标深度五种配置共用 [Surface](../tools/j12_map.py)。每个新片段重建调度器并重置模型状态。彩色流依然可单独运行，缺深度返回 `NO_SENSOR`。

1. 检查来源已声明配准、帧号和尺寸相同、时间差严格小于 20 ms、时间戳递增。无时间戳时只允许显式确认的配对清单。配准质量由输入侧保证。
2. 一帧生成一张只读 FP32 米制图 `map_m`。无效像素保存为零，不能解释为零距离。整图缺测直接拒绝。
3. 只取同帧检测框，裁出中心宽高各一半的区域，按原始有效像素计算 P10、中位数和覆盖率。区域无效不影响其他框。目标很小、背景穿过框、反光或遮挡时，区域统计可能偏离真实物体表面。

| 公开样本 | 通过独立查表的深度图 | 可用区域 / 非退化框 | 全图转换与所有区域计算 P95 |
|---|---:|---:|---:|
| [TUM](../evidence/2026-12-28/visual/tum-map.json) | 30 / 30 | 122 / 125 | 2.072 ms |
| [Redwood](../evidence/2026-12-28/visual/redwood-map.json) | 5 / 5 | 10 / 10 | 1.869 ms |

合计 135 个检测框中 132 个有值，2 个低覆盖，1 个无深度。每帧每框各计一次，重复出现的物体没有去重。这些结果仅验证给定框的取值可用性。没有物体检测真值或独立距离真值。P95 是单次小样本，排除文件读取、YOLO 推理和摘要计算。两组中心区域单独取值 P95 分别为 0.362 和 0.396 ms，两种计时覆盖不同工作量。现有 TensorRT 引擎加载时提示设备型号兼容性警告，移植时在目标板重建并复测。

在同一目录使用 [J09 的原生库](j09-vision.md)和已构建的 M3 引擎。校验脚本在 CPU 上用查表重建每张米制图，按直方图累计频数核对每个上报区域。板端和 Windows 分别校验通过。

```bash
python3 -B tests/test_j12_map.py
for ds in tum redwood; do
  python3 -B tools/j12_replay.py --root "$DATA/$ds" --engine "$M3" --lib ./libev_cpu.so --out "$DATA/$ds-map.json"
  python3 -B tools/j12_check_map.py --root "$DATA/$ds" --report "evidence/2026-12-28/visual/$ds-map.json"
done
```

## 只有 RGB 时估计相对远近

公开机器人视频经常没有配套深度。五个任务配置可以显式指定 `mono_path` 以启用 `relative`，默认每 6 帧请求一次。引擎到第一次单目请求才加载。`depth` 仍按原有规则只接收配准深度，缺测时不输出米数。只要提供配对输入，即使错位或无效也不会以估计覆盖错误。

[MiDaS v2.1 Small ONNX](https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx)使用[上游 MIT 许可](https://github.com/isl-org/MiDaS/blob/master/LICENSE)。参考[官方 ONNX 脚本](https://github.com/isl-org/MiDaS/blob/master/tf/run_onnx.py)，RGB 除以 255，双三次缩放到 256×256 并转为 NCHW。此模型已包含通道归一化，前处理用 FP32。静态输入名为 `0`，输出名为 `797`，结果回到原始图像大小。

- `relative_inv` 越大表示预测越近。只比较同一帧中的相对顺序，大小不能跨帧直接解释，也不代表米制深度。未执行的帧不发布新图。
- 先检查网络输出再缩放。在 Jetson 上，将常数 1 的 256×256 图缩放为 64×48，最小值为 0.99999994。若只比较插值后的极值，就会把常数输出误判为有效。
- 评测只把彩色图交给模型。对 640×480 图像固定采样 16×12 网格，起点 (20,20)，间隔 40 像素。只比较两个原始深度像素都有效、轴向距离相差至少 10 cm 的点对。更近的点必须有更高的逆深度分数，相同分数不算正确。按点对数汇总，大量点对共享相同像素，不能视为独立实验。它是本项目定义的顺序评测，不对应官方深度榜单。

### 复现

```bash
python3 -B tests/test_j12_mono.py
echo "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58  model-small.onnx" | sha256sum -c -
trtexec --onnx=model-small.onnx --saveEngine=mono.engine --fp16 --skipInference --memPoolSize=workspace:384MiB --builderOptimizationLevel=2
python3 -B tools/j12_order.py --model model-small.onnx --relative mono.engine --rgbd "$DATA" --clip "$CLIP" --engine "$M3" --lib libev_cpu.so --out "$NEW"
```

`DATA` 下为上述 tum、redwood 目录，`CLIP` 与[混合回放](j09-vision.md)相同。`M3` 为物体检测引擎。前六项单目测试不需要模型。

### Jetson 实测

同一台 Orin Nano 8 GB、同一份模型，比较 ONNX Runtime 双线程 CPU 与启用 FP16 的 TensorRT。包含前处理、同步推理、恢复原分辨率、有效性检查，排除模型加载、文件读取和评分。每组预热 3 次，正式测一次。CPU 与 GPU 后端、精度和运行时一并发生变化，不能把全部收益归于半精度。

| 样本 | 有效点对 | CPU 顺序正确率 | TensorRT 顺序正确率 | CPU / TensorRT 服务 P95 |
|---|---:|---:|---:|---:|
| TUM desk 30 帧 | 277,389 | 82.9013% | 82.8245% | 246.26 / 8.22 ms |
| Redwood 5 帧 | 67,540 | 84.1679% | 84.1783% | 245.46 / 7.98 ms |

[TUM / Redwood 和 DROID 逐次结果](../evidence/2026-12-28/visual/order.json)中，TUM P95 约缩至原先的 1/30，顺序正确率下降 0.0768 个百分点。两组小样本无法推断陌生机器人场景的准确率。校验命令 `python3 -B tools/j12_order.py --verify evidence/2026-12-28/visual/order.json` 复算计数与时间。重新生成深度图需要原模型、图像和 GPU。

DROID 同一段 120 帧预解码输入以 30 Hz 发出，检测逐帧执行。先只开目标检测与相对深度，按逐帧、每 6 帧、每 6 帧、逐帧运行。框结果摘要一致。RGB 无标注深度，只比较时延和更新频率。这里的时延计至进程内回调，并非传感器到执行器。

| 单目规则 | 每轮产生新图 | 两轮按共同 33.33 ms 限制交付 | 更新率 | 两轮最大相邻更新时间差 | 请求响应 P95 |
|---|---:|---:|---:|---:|---:|
| 逐帧 | 120 | 240 / 240 | 30 Hz | 33.95 ms | 16.84–16.85 ms |
| 每 6 帧 | 20 | 40 / 40 | 5 Hz | 200.36 ms | 17.02–17.08 ms |

每 6 帧一次节省了 5/6 的单目调用，更新间隔约增至 200 ms，快速变化可能落在两次更新之间。按时率相同不代表同样及时发现新目标。单目与检测同跑时每 6 帧采样一次系统 MemAvailable，最低约 4.96 GiB。进程历史峰值 RSS 约 819 MiB。两项都不能代表独占显存。未测这组单目调度的节能幅度。

### 叠加其他感知任务

沿用 [J09 混合配置](j09-vision.md)，在同段 DROID 前 120 帧同时增加 5 Hz 相对深度。复跑时给 `tools/j09_mixed.py` 的 RGB 命令追加 `--relative mono.engine`。在 [四轮短测](../evidence/2026-12-28/visual/droid-relative.json)中，错峰后每轮检测按时从 110 / 120 提高至 120 / 120，检测 P95 从 46.67–46.92 ms 降至 12.98–13.01 ms。分割响应 P95 升至 202.79–207.26 ms。系统可用内存采样最低 4.58 GiB。

按相对深度原定的 200 ms 周期，每轮 20 次均按时。但按请求发出后 33.33 ms 内拿到图计算，集中执行两轮为 0 / 40，错峰两轮仅 3 / 40。后者响应 P95 约 61 ms，相邻图更新间隔最长 229.23 ms。不能把 5 Hz 的结果标成逐帧深度。没有手候选时不跑关键点，DROID 没有米制深度。上述混合回放只记录相对深度是否有效，框摘要不含低频图。

## 同期限任务的先后顺序

上一轮错峰调度虽满足 200 ms 周期，单目图通常要等到下一个输入时刻才处理。检查任务顺序发现，手、姿态和相对深度都以 6 帧为周期。同一截止时间内先执行耗时较长的任务，留给单目分支的预算不够。增加可选的 `depth_first`，只在截止时间与周期相同时先尝试相对深度，预算不足仍然让位。逐帧主任务顺序不变。

[第一批](../evidence/2026-12-28/visual/depth-trial.json)和[独立启动复测](../evidence/2026-12-28/visual/depth-repeat.json)各运行 spread、depth_first、depth_first、spread。两批都重复同一个 DROID 片段，分别预热。应把结果理解为运行时重复性，不代表新场景泛化。下面的计数都从原始请求发出开始，统计首个 33.33 ms 周期内进程内回调交付的次数。P95 列给出四个单轮 P95 的范围。

| 任务 | spread 首周期 | depth_first 首周期 | spread P95 | depth_first P95 |
|---|---:|---:|---:|---:|
| 单目相对深度 | 6 / 80 | 80 / 80 | 60.99–61.19 ms | 25.53–26.27 ms |
| 物体检测 | 480 / 480 | 480 / 480 | 12.80–13.40 ms | 12.67–13.43 ms |
| 姿态 | 43 / 80 | 3 / 80 | 55.11–55.24 ms | 90.54–90.68 ms |
| 手部 | 35 / 80 | 1 / 80 | 54.93–55.41 ms | 65.65–90.13 ms |

两种策略都满足各自声明的周期时限。单目图最长相邻交付间隔从 229.38 ms 降至 204.95 ms，依然只请求 5 Hz。四轮对四轮的检测摘要一致。没有手候选时手部交付内容为空，以上统计不代表识别成功。系统可用内存两个策略均采到约 4.59 GiB 的最低值。结论只适用于该短测负载。需要较快空间提示时可用 `depth_first`，看手或人体的任务优先维持 `spread`，另用有人手真值的视频评测。没有在系统中全局切换默认优先级。

```bash
python3 -B tools/j09_mixed.py --engine "$M3" --lib libev_cpu.so --clip "$CLIP" --relative mono.engine --depth-trial --out "$NEW"
python3 -B tools/j09_mixed.py --verify evidence/2026-12-28/visual/depth-trial.json
python3 -B tools/j09_mixed.py --verify evidence/2026-12-28/visual/depth-repeat.json
```
