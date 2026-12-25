# J02 晚间/周末实拍步骤

前提：打印棋盘格（`j02_calibrate.py board` 生成），贴平在硬板上，**量实际格长**；一把尺。相机固定后不再移动。

```bash
cd ~/jetson-inference-edgevision/projects/edgevision
R=~/edgevision-evidence/perception/J02/J02-<日期>-real
DEV=/dev/v4l/by-id/usb-Generic_Web_Camera_20250708V1.000-video-index0
python3 -B tools/j02_calibrate.py board --out $R/board.png            # 先建目录 mkdir -p $R
# 内参：≥12 个姿态，覆盖中心、四角、不同距离和倾角；每次摆好后执行
python3 -B tools/j02_calibrate.py capture --device $DEV --out $R/views --name v01
python3 -B tools/j02_calibrate.py intrinsics --images $R/views --rows 6 --cols 9 --square-mm <实测值> \
  --holdout-every 4 --out $R/intrinsics
# 桌面：固定机位后拍一张空桌参考图，在图上读取实测点像素，填入两份 CSV（模板见 templates/）
python3 -B tools/j02_calibrate.py desk --calibration $R/intrinsics/calibration.yaml \
  --fit $R/desk_fit.csv --holdout $R/desk_holdout.csv --out $R/desk
# 之后检查漂移（超限返回非零，应令标定失效）
python3 -B tools/j02_calibrate.py verify --calibration $R/intrinsics/calibration.yaml --desk $R/desk/desk.json \
  --points $R/recheck.csv --max-mm 5
```

检查：`intrinsics/overlay/` 里角点与十字重合；`report.json` 中 `rejected` 的原因；拟合与留出 RMS；`grid_cells_covered_of_9`。
桌面毫米误差只以 `desk/report.json` 的留出点为准（中位数、P95、最大值、无效比例）；重投影误差不等于桌面精度。
只有接触桌面的点可换算毫米；`locate` 默认 `--on-plane unknown` 会拒绝。标记位姿（`marker`）需已量边长与独立位姿真值，否则只报投影残差。
