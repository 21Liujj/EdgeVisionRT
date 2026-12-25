# J02 · 电脑屏幕棋盘格标定

周末在家用笔记本、显示器或平板显示棋盘格。USB 相机接 Jetson，用毫米尺量屏幕图案的实际格长。有能固定相机的支架更方便。

## 1. 显示棋盘格并量格长

1. 在电脑上打开 [9×6 内角点棋盘格 PNG](../docs/assets/board_9x6_22mm_A4.png)，用图片查看器全屏等比例显示，保留四周白边。关闭通知和浮动菜单。
2. 用尺量同一行第 1 到第 9 个**内角点**之间的距离，再除以 8。用同一方法量一列第 1 到第 6 个内角点的距离，再除以 5。量角点之间的距离时排除白边。举例，横跨 8 格量到 160 mm，则单格为 20 mm。
3. 横竖两次测算在读尺精度内应一致。明显不一致时，先检查图片有没有被拉伸，再重新量。记录显示器、显示比例和实测格长。PNG 文件名里的 `22mm` 用于打印，屏显时使用自己的实测值。

## 2. 用 Jetson 的 USB 相机拍屏幕

以实际工作需要的相机模式采集。下面用 J01 已用的 640×360、YUYV、30 fps。先确认设备没有被别的程序占用。相机对焦和裁剪状态保持一致。移动屏幕或相机，让棋盘覆盖画面中心和四角，从不同距离和倾角拍。保留棋盘的白边和全部 54 个内角点，目标约 12 张可用照片。遇到屏幕反光、条纹、模糊或角点缺失时，调整角度或亮度后另拍一张。

在 Jetson 上进入包含 `tools/j02_calibrate.py` 的 EdgeVisionRT 工程目录。已有板端工作树也可直接运行下列命令。

```bash
cd ~/jetson-inference-edgevision/projects/edgevision
cal_runs="$HOME/edgevision-evidence/perception/J02"
mkdir -p "$cal_runs"
cal_run=$(mktemp -d "$cal_runs/J02-screen-$(date +%Y%m%d)-XXXXXX")
camera=/dev/v4l/by-id/usb-Generic_Web_Camera_20250708V1.000-video-index0

# 每次调整姿态并确认取景后拍一张。下一张把 --name 改成 v02、v03 等。
python3 -B tools/j02_calibrate.py capture --device "$camera" \
  --width 640 --height 360 --fps 30 --out "$cal_run/views" --name v01
```

## 3. 求内参 K 和畸变 D

采完后运行下列命令，按提示输入实际量到的单格毫米数，用小数点输入。如有重拍，留出图像可用 `--holdout v04.png v08.png v12.png` 明确指定，确保留出组覆盖不同姿态且角点可识别。

```bash
read -r -p '实测单格长度（mm）: ' square_mm
python3 -B tools/j02_calibrate.py intrinsics --images "$cal_run/views" \
  --rows 6 --cols 9 --square-mm "$square_mm" --holdout-every 4 \
  --out "$cal_run/intrinsics"
```

查看 `intrinsics/overlay/` 和 `intrinsics/report.json`。确认角点与叠图吻合，记录识别失败的图、有效视图数、覆盖格数和留出重投影误差。标定文件在 `intrinsics/calibration.yaml`。复算用一个新的输出目录，保留原始结果。

## 4. 回到工作台，验证桌面毫米坐标

把 USB 相机固定到实际工作的桌面机位。用尺量出至少四个分布良好、非共线的拟合点，再单独布置几个覆盖中心和边缘的检查点。用小胶带角标记位置，拍一张能看到标记的桌面参考图。复制[拟合模板](j02_desk_fit.csv)和[留出模板](j02_desk_holdout.csv)，填写原始图像的像素坐标和用尺量到的桌面坐标。

```bash
cp templates/j02_desk_fit.csv "$cal_run/desk_fit.csv"
cp templates/j02_desk_holdout.csv "$cal_run/desk_holdout.csv"
# 填写两份 CSV 后运行
python3 -B tools/j02_calibrate.py desk --calibration "$cal_run/intrinsics/calibration.yaml" \
  --fit "$cal_run/desk_fit.csv" --holdout "$cal_run/desk_holdout.csv" --out "$cal_run/desk"
```

桌面毫米误差以 `desk/report.json` 的独立检查点为准。报告中位数、P95、最大值与无效比例。内参留出误差用像素表示，单独记录。桌面输出只适用于桌面上的点。移动工作相机后重新拟合或检查 H，改变焦距、裁剪或采集模式后重新核对 K/D。
