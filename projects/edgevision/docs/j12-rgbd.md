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
