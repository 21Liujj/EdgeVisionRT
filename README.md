# EdgeVisionRT — Jetson 机器人端侧感知与操作验证

**[12 月 30 日实板交接与验收表](projects/edgevision/docs/home-2026-12-30.md)**　[F407 对时与恢复](projects/edgevision/docs/j06-holdover.md) · [小瓶按需裁剪](projects/edgevision/docs/j04-union.md) · [DFL 量化回退](projects/edgevision/docs/j01-dfl.md) · [USB 相机预检](projects/edgevision/docs/j01-preflight.md)

[实验总览与验收目标](projects/edgevision/docs/milestone-2026-12-27.md) · [公开基线与业务指标](projects/edgevision/docs/business-baselines.md) · [J01–J15 进度](projects/edgevision/docs/aerial-progress.md) · [大疆端侧 AI 系统岗位逐项核对](projects/edgevision/docs/dji-audit.md)

[Jetson 本机只读 Agent 与调度](projects/edgevision/docs/agent-products.md) · [同批机器人视频与 Qwen 视觉剪枝对照](projects/edgevision/docs/j13-flow.md) · [可复算数据](projects/edgevision/evidence/2026-12-27/flow/)

**[打开交互实验室 →](https://21liujj.github.io/EdgeVisionRT/)**　切换机器人终帧上的 FP16 / INT8 混合精度，查看同一指令的六帧证据、逐层耗时、设备恢复和 LCD 离线预览。

[检测器量化实测](projects/edgevision/docs/j01-ptq.md) · [机器人视频与任务配对](projects/edgevision/docs/j13-linked.md) · [双屏通信](projects/edgevision/docs/j07-dual-display.md) · [展示源码](showcase/)

[YOLOv8n 全量 COCO 与 CUDA Graph 对照](projects/edgevision/docs/j01-coco-full.md)　Jetson FP16 在 5,000 张验证图上测得 AP 37.33%。同引擎固定输入下，图重放的单流吞吐从 250.34 提升至 282.07 请求/秒。在线采集链路另行验收。

当前用[光轮智能与 RoboReward 公开机器人数据](projects/edgevision/docs/j13-public.md)评估指令理解和操作进度。Jetson 负责感知、回放和板端推理。USB 摄像头用于驱动与采集链路验证。野火 STM32F407 负责时序测量和[工业总线联调](projects/edgevision/docs/j06-workcell.md)。历史人手移杯案例保留为[离线回归](projects/edgevision/docs/j14-replay.md)。

[系统架构](projects/edgevision/docs/aerial-indoor.md) · [实测进度](projects/edgevision/docs/aerial-progress.md) · [2027 投递与验收建议](projects/edgevision/docs/roadmap-2027.md) · [单瓶实拍复盘](projects/edgevision/docs/j05-real-replay.md)

**2026-12-27**　[阶段总结与业务指标](projects/edgevision/docs/milestone-2026-12-27.md) · [可复算的评分、时限和串口记录](projects/edgevision/evidence/2026-12-27/README.md) · [30 FPS、INT8 与设备驱动对照实验](projects/edgevision/docs/edge-deployment.md)

各阶段源码、测试和优化实验入口在 [projects/edgevision](projects/edgevision/README.md)。换电脑请先看[新窗口接管](projects/edgevision/docs/prompts/HANDOFF.md)。

## 原有工程 · Jetson Orin Nano 端侧三级级联感知系统

> 单 Jetson Orin Nano Super 8GB + 单 USB 摄像头，完成 **4ms 常驻检测 → 开放词汇补检 → VLM 语义确认** 的三级级联。
> 融合三个边缘 AI 项目为单一仓库，COCO val2017 全量实测，Docker 单容器交付。
>
> [English](./README_EN.md) | **中文**

## 一句话

在 8GB 统一内存的 Jetson 上，让 YOLOv8-n（4.3ms）常驻守门、NanoOWL（开放词汇）补漏检、Qwen2-VL（2B）做语义确认——三级串行、一次只活一个模型，不爆显存。

## 架构

```
USB 摄像头 → edgevisiond (C++, YOLOv8-n FP16 常驻, 4.3ms/帧)
   │ 低置信/漏检 (streak>=3)
   ▼ pending_review/<stamp>/ (crop.jpg + meta.json, 原子写入)
agent.py → nanoowl_worker (子进程, 用完即退)
         → qwen_worker → qwen_ask (子进程, 用完即退)
```

```text
edgevisionrt/                  ← 唯一仓库
├── apps/edgevisiond/          C++ daemon：常驻 YOLOv8-n FP16 + review 触发
├── control_service/           Python 调度：agent / scheduler / worker_dispatch
│   ├── paths.py               统一路径解析（config + 环境变量 + 仓库回退）
│   └── workers/               nanoowl_worker / qwen_worker（临时子进程）
├── vendors/                   融合进来的 donor 源码（只放代码，不放引擎）
│   ├── nanoowl/               run_nanoowl.py / eval_nanoowl_coco.py / nanosam C++ 源码
│   └── edgeqwen/              runtime.cpp / memory_monitor / qwen_ask.cpp
├── models/MANIFEST.md         大 TensorRT 引擎清单（不进 git，板上落盘）
├── third_party/               nanoowl python 包 + torch2trt-0.5.0-py3.10.egg
├── config/device_config.json  唯一配置源
├── eval/                      COCO 双跑入口（run_yolo_coco.sh / run_owl_coco.sh / compare.py）
└── deploy/                    Dockerfile + entrypoint.sh + run_board.sh（单容器）
```

**设计原则**：代码进仓库（`vendors/`），大引擎走 MANIFEST 清单管理；单容器单 CUDA 上下文，worker 串行子进程，用完即退。

## 实测数据（板上，Jetson Orin Nano Super，MAXN_SUPER）

COCO val2017 全量 5000 张：

| 模型 | AP | AP50 | APsmall | 延迟/张 |
|---|---|---|---|---|
| YOLOv8-n FP16（常驻） | 0.216 | 0.301 | 0.070 | 4.34ms |
| NanoOWL 开放词汇（补检） | 0.259 | 0.408 | 0.095 | ~28ms 摊销 |

杯子实拍三级闭环（镜头前真杯子）：YOLO 漏检 → OWL 空回（硬 case）→ Qwen 正确回答 "Yes, there is a cup. It is on the right side of the image."

## 快速开始（板上）

```bash
# 1. 原生运行
cmake --preset board-native && cmake --build build/board
./build/board/edgevisiond --engine models/yolov8n_fp16.engine \
  --device /dev/video-edgevision --sock /tmp/edgevisiond.sock \
  --sessions ./sessions --http 8080
python3 control_service/agent.py --sock /tmp/edgevisiond.sock

# 2. Docker 单容器（推荐）
docker build -f deploy/Dockerfile -t edgevisionrt:board .
bash deploy/run_board.sh   # CDI GPU + 引擎/会话挂载，daemon+agent 同容器

# 3. COCO 双跑评测
bash eval/run_yolo_coco.sh   # YOLO 全量
bash eval/run_owl_coco.sh    # NanoOWL 全量（需 pycocotools）
```

## 实时监测（M10：H.264 + RTSP）

> `/snapshot.jpg` 轮询还在，新增 **H.264 / RTSP 实时流**：带框的 480px 注解帧直推
> `rtsp://<板子IP>:8554/live`，推理线程永不阻塞（`appsrc max-buffers=2 drop=true`）。

- 管线：`appsrc(BGR) → videoconvert → x264enc(ultrafast/zerolatency, 800kbps) → rtph264pay`，内嵌 `gst-rtsp-server`，无需外部 mediamtx
- Jetson 硬编码：一行切换 `--rtsp-encoder nvv4l2h264`（`nvvideoconvert + nvv4l2h264enc`，找不到自动回落 x264）
- 实现：`include/edgevision/rtsp_server.h` + `src/stream/rtsp_server.cc`（`edgevision_stream` 静态库，`EDGEVISION_ENABLE_RTSP` 开关）
- 接入点：`apps/edgevisiond/main.cc` 的 `update_snapshot` 里懒启动（首帧真实宽高）+ `rtsp.push`
- 参数：`--rtsp <port>`（默认 8554，`0` 关闭）`--rtsp-encoder x264|nvv4l2h264`；容器用 `EDGEVISION_RTSP` / `EDGEVISION_RTSP_ENCODER` 覆盖
- Docker 已含运行时库（`gstreamer1.0-plugins-*` + `libgstrtspserver-1.0-0`），`run_board.sh` 映射 `-p 8554:8554`

```bash
# 板上原生：RTSP 默认已开
./build/board/edgevisiond --engine models/yolov8n_fp16.engine \
  --device /dev/video-edgevision --sock /tmp/edgevisiond.sock \
  --sessions ./sessions --http 8080 --rtsp 8554
# 关掉：--rtsp 0；换硬编码：--rtsp-encoder nvv4l2h264

# 观看（任选一）
ffplay -rtsp_transport tcp rtsp://<板子IP>:8554/live
gst-launch-1.0 rtspsrc location=rtsp://<板子IP>:8554/live latency=0 ! rtph264depay ! avdec_h264 ! autovideosink
```

## 文档

- 进度唯一真相源：`docs/progress.md`
- 融合验证报告：`docs/m8_fusion_report.md`
- 各里程碑技术分析：`docs/m1~m7_tech_analysis.md`

## 工程约束

- `sent != accepted != completed`：每个 start/stop/record 操作三态分离
- 禁止 VideoCapture 走捷径、禁止固定 sleep 等设备、禁止伪造推理结果
- Mock/Replay 必须显式声明，不计入板端验收
