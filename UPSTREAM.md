# Upstream & contribution ledger

2026-12-30 · [主机对照](projects/edgevision/docs/host-5070.md)复用 RTMDet-Ins-tiny、RoboInter-DROID、RoboReward 与 Qwen3-VL-2B-Instruct。新增候选排序与独立留出、视觉前馈层切片、同图编码复用、匿名任务评分绑定和 [站点](showcase/) 回放。早期级联说明和 [九个板端快照](archive/board-snapshot/)已归档，未修改上游权重、驱动或固件。

2026-12-30 · [交付复核](projects/edgevision/docs/home-2026-12-30.md)对应 661dde0 的实板测试。仅同步脱敏结果清单，原始日志和固件构建物仍留在各自实验目录。

2026-12-30 · [J01 量化回退](projects/edgevision/docs/j01-dfl.md)复用旧 M3、COCO 子集与 DROID 终帧。新增 ONNX 变换、匹配及负对照脚本、汇总、测试与 CTest 入口。模型、输入和构建日志未入库。

2026-12-30 · [展示站生成器](showcase/build_results.py)从已入库的 J04、J14、J06 脱敏汇总生成 results.js。站点沿用原有媒体，未加入录像或实板日志。

2026-12-30 · [续约恢复](projects/edgevision/docs/j06-holdover.md)在旧主机快照的启动补丁之后叠加可选稳态和租约探针。四批仅共享计数和摘要，不含原始串口数据。

2026-12-30 · [按需裁剪](projects/edgevision/docs/j04-union.md)复用既有匿名输入、缓存和 RTMDet 引擎，仅提交判定逻辑、基准、测试与脱敏数值。[相机恢复](projects/edgevision/docs/j01-preflight.md)复用既有探针。

2026-12-30 · [J01 预检](projects/edgevision/docs/j01-preflight.md)、[J09 首周期调度](projects/edgevision/docs/j09-balance.md)、[J12 网格](projects/edgevision/docs/j12-near.md)和 [J11 配对审计](projects/edgevision/docs/j11-completion-audit.md)复用冻结视频、已有引擎和 TUM、Redwood 数据，不改默认模型或在线配置。

2026-12-30 · [F407 静态任务、DMA 和可选背光](projects/edgevision/docs/j06-freertos.md)仅提交自研代码与依赖锁，FreeRTOS、CMSIS 和设备头外部获取。[PTY 故障矩阵](projects/edgevision/docs/j06-pty-faults.md)复用外部主机探针。

2026-12-30 · 补全 [J04 匿名连续性](projects/edgevision/docs/j04-continuity.md)工具、单测与板端裁剪复核，[J14 审计](projects/edgevision/docs/j14-clearance-audit.md)独立读回历史 MCAP，核对新推理和原手缺口。未引入原始片段或修改标注。

2026-12-30 · [J06 串口与 IMU](projects/edgevision/docs/j06-reopen.md)接续未提交的 IMU 复算器，增加线协议、量程和估计核验与六轮启动对照。保持 FW 1.11 和外部探针不变，提交脱敏汇总。

2026-12-29 · [J04 小瓶](projects/edgevision/docs/j04-bottle.md)新增中央裁剪双端推理、低分候选分析和原配置回退。J06 增加分代时钟统计与离线交接检查，无固件更改。J09 与 J10 仅增加端边协同 P1 规划。

2026-12-29 · [J04 机器人目标框回放](projects/edgevision/docs/j04-robot-misses.md)复用冻结的 YOLOv8n、RTMDet-Ins-tiny 与 RoboInter-DROID 14 段。拆分 NumPy 框处理，新增匿名双端回放、固定切片和主机配对计分。无新权重、视频或标注入库。

2026-12-29 · [J01 双端复测](projects/edgevision/docs/j01-dual.md)复用冻结的 YOLOv8n、COCO、自采与合成输入，补充 GPU 直接对照和阈值差异记录。只纳入汇总与摘要。

2026-12-28 · J09 与 J12 复用相同 MiDaS、J03/J04 和 DROID 输入做同期限优先级对照，未新增权重或图像。

2026-12-28 · J12 采用 isl-org/MiDaS v2.1 Small 官方 ONNX（MIT），SHA-256、出处和预处理见 projects/edgevision/docs/j12-rgbd.md。引擎和权重未入库。

2026-12-28 · J09 混合任务只保留定时轨迹、统计与摘要。TUM 和 DROID 复用已有样本，案例来源列于 projects/edgevision/docs/robot-vision-use-cases.md。

2026-12-28 · J12 仅归档 TUM 与 Open3D Redwood 的样本摘要和区域派生读数。下载源、单位及重建命令见 projects/edgevision/docs/j12-rgbd.md；J09 使用现有 J03/J04 引擎和合成测试。

2026-12-28 · [CPU 预处理与候选提取](projects/edgevision/docs/j09-vision.md)在原有 OpenCV 缩放和 NumPy NMS 间新增自写 C++17 与 NEON 路径及差分测试。

2026-12-28 · [RoboInter-Data](https://huggingface.co/datasets/InternRobotics/RoboInter-Data) 研究用 14 段 DROID 物体框，保留上游权利与来源，新增分片读取、模板匹配、LK 几何修正、重检门控和独立评估。仅发布计算指标。

2026-12-28 · [轻量视觉对照](projects/edgevision/docs/j09-vision.md)复用同一批匿名 DROID 检测结果，新增逐帧匹配和离线复算工具。未引入第三方权重。

2026-12-28 · [J09 对照](projects/edgevision/docs/j09-scheduling.md)复用上一轮 teetone/RoboReward 验证子集、M3 引擎、OpenCV 光流和千问接口。新增 C++ 调度规则、Python 回放与评测、匿名数值证据、[开发技能索引](projects/edgevision/AGENTS.md)与离线检查均为本项目 AI 辅助实现。根目录原工程说明移至 docs/legacy-daemon-*.md，按需查阅。未引入新的第三方模型。

2026-12-27 · [同批机器人回放](projects/edgevision/docs/j13-flow.md)继续使用下列 teetone/RoboReward 固定验证划分。新增 CSV 仅含行号和本项目推理数据。视觉结构修改基于已有 Qwen3-VL-2B-Instruct 导出和本机 TensorRT Edge-LLM 构建工具。轻量调度使用 OpenCV LK。新增 [本地诊断 Agent](projects/edgevision/docs/agent-products.md)、MCP stdio 子集、证据和测试均为本项目 AI 辅助实现。无权重、私有 SDK 或个人采集内容。

## 2026-12-27 · 公开机器人评测、工位总线与离线交付

- [交互展示](showcase/)在 GitHub Pages 公开 3 个任务的匿名终帧与六帧拼图。图像来自 [teetone/RoboReward 固定版本](https://huggingface.co/datasets/teetone/RoboReward/tree/469b9af76e8539e8d2ac553b081307738fd92ca5) 的 [DROID](https://droid-dataset.github.io/) 子集，沿用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，验证行号 2196、2396、2494。已抽帧、缩放、填边和拼图，网页动态叠加预测，任务文本译为中文。其余图片、个人相机内容、模型和原始日志仍留在本地。新增 [PTQ 实验](projects/edgevision/docs/j01-ptq.md) 复用 M3 冻结模型和解析器。实验、[DP v1 离线协议](projects/edgevision/docs/j07-dual-display.md)与前端为本项目 AI 辅助实现。

- [实验摘录](projects/edgevision/evidence/2026-12-27/README.md)保留 teetone/RoboReward 的 CC BY 4.0 参考分数及行号，附本项目预测、相对时间和复算程序。新写逐张量误差工具、测试与[部署对照设计](projects/edgevision/docs/edge-deployment.md)，AI 辅助实现。J06 [可选主机补丁](projects/edgevision/docs/j06-clock-start.md)基于个人 J12 source-v2 探针，文中记录修改前后文件摘要，未纳入外部源码树或修改板上固件。

- [DROID 扩展实验](projects/edgevision/docs/j13-droid28.md) 沿用上述公开验证集和原生桥，新增同进程串行推理、源轨迹分组对照、输入与时间戳核验及本机审阅工具，AI 辅助实现。公开数据、模型和派生图片未纳入源码。

- [J13](projects/edgevision/docs/j13-public.md) 使用 LightwheelAI 发布的两个 Apache-2.0 数据集和 teetone/RoboReward 的 CC BY 4.0 验证样本。工具新增双视角检查、匿名抽帧、盲评与分级复算。生成图像做了缩放、填边和拼图，均留在本地证据目录。推理沿用现有 J10 Qwen3-VL 桥接接口。
- [工位台架](projects/edgevision/docs/j06-workcell.md) 增加经典 CAN 心跳、Modbus RTU 输入寄存器、C99 编解码与跨语言回归。Linux v5.15.148 上游 gs_usb.c 按 GPL-2.0-only 在板端独立编译，未收入仓库或加载。
- J05 使用有界解码。J07 增加可安装 SDK、外部消费者和 ROS 2 录包回读。J10、J11、J14 增加离线指令绑定、证据校验、缓存重复回放与本地审阅页面。代码、测试和文档有 AI 辅助，保留模型及数据归属。软件测试和实物验证分表。

## 2026-12-27 · 实拍回放与串口验证

- J02 新增 `tools/j02_desk_check.py`，复用原有标定加载和 `verify`，仅对已保存的四点 A4 参考画面做复核。未重写标定结果。

- J06 实物复验在原生探针外扩展离线检查，核对新会话的时钟有效性与未配对请求。临时加载的 Linux 5.15.148 CH341 驱动来自上游，来源见[硬件记录](projects/edgevision/docs/j06-hardware.md)。不包含内核模块或固件二进制。新增 `tools/j06_can.py`、`tests/test_j06_can.py` 独立台架协议模拟。
- J11 新增 `tools/j11_task.py`、`tests/test_j11_task.py` 和规则说明，使用 J05 结果和显式任务观测做保守离线判定。J05、J06、J11 本轮工具与文档有 AI 辅助开发，硬件复位由用户完成。

- J01、J02 复用已有采集、推理和标定工具。新增 12 张自采图参与板侧 28 张对照，桌面定位使用 4 个独立检查点。详见[实测台账](projects/edgevision/docs/aerial-progress.md)。
- J05 新增 `tools/j05_mask_dedup.py`、`tools/j05_clearance.py` 及对应单测，分别审计同类掩膜重复和放置后的可见手分离。复用原始感知缓存与跟踪状态机，默认流水线保持原样。[实拍回放](projects/edgevision/docs/j05-real-replay.md)保留原版与可选变体的区别。
- J06 沿用 J12 `source-v2` 快照的 wire v1 和原生 `mcu_bridge_probe`，新增 `tools/j06_protocol.py`、`tools/j06_pty.py`、`tools/j06_serial.py` 及 `tests/test_j06_serial.py`。原探针来源与哈希见[串口仿真记录](projects/edgevision/docs/j06-serial.md)。本项只覆盖 Linux 伪终端和日志复核。

## 机器人多模态视觉感知与操作理解 · 2026-12-25

[技术分工](projects/edgevision/docs/aerial-decisions.md) · [跨平台协议](projects/edgevision/docs/aerial-cross-platform-ai.md) · [历史版本](projects/edgevision/docs/archive/2026-12-24-wheeled.md)

- 本轮变更限规划、知识清单、任务与开发入口。V3.1 继续保留原许可证、上游版本、真实证据和未通过项。
- J01 从 M3 的固定模型、同图参考和真实采集探针开始。新增脚本与源码按实际提交另记。J03–J05 与 J10 的模型、J06 的固件、J11–J13 的数据须分别登记授权、donor、权重与构建来源。
- J01-20261225-r1 个人改动：新增 `tools/j01_{dataset,host_reference,compare,stats}.py`、`j01_{usb_run,run_host,replay}.sh`、`tests/test_j01_tools.py`；`capture_inference_probe.cpp` 补结束时分母与协商格式；`yolo_reference.py` 抽出等价的 `letterbox()`（M3 语料逐字节一致）。检测/推理路径复用 M3/M5，无性能或精度改进声明。
- J01–J05 AI 先行开发：新增 `tools/j01_evening.py`、`j02_calibrate.py`、`j03_pose.py`、`j04_instances.py`、`j05_interaction.py`、`perception/edgevision_perception/`、`templates/j02_*`。第三方模型（不入 Git）：Ultralytics yolov8n-pose（AGPL-3.0）、OpenMMLab RTMDet-nano hand / RTMPose-m hand / RTMDet-Ins-tiny 权重（Apache-2.0）。`rtmdet_ins.py` 是按官方结构的个人重写，非 mmdet 代码。
- 2026-12-25 下午优化轮：新增 `perception/edgevision_perception/{rtmdet_post,tracking_reid}.py`、`tools/{j04_optimize,j04_tracking,j03_eval,j03_detector_trt,j05_pipeline}.py`；改动 `rtmdet_ins.py`、`trt_runner.py`、`interaction.py`。评测用数据（不入 Git）：COCO val2017 与 COCO-WholeBody val 标注（非商用研究许可）。
- 对同一输入保留原版、等价适配、源码变体与回退。分开报告上游已有能力和个人贡献。

The pinned inference dependency is a personal fork of [dusty-nv/jetson-inference](https://github.com/dusty-nv/jetson-inference).
Its NVIDIA MIT license and original layout are preserved. Original project introduction:
[README.upstream.md](https://github.com/21Liujj/jetson-inference/blob/b0a7aaf689f49eaaae157bb496c076a7555c9a44/README.upstream.md).

| Component | Frozen commit | Role |
|---|---|---|
| jetson-inference | `45da40a8f3c180191b269f57f736caaa025b8a69` | TensorRT inference and applications |
| jetson-utils | `6d5471c97dad443776d2339569a4d1145f034a9e` | Camera/video input, CUDA utilities |
| ros_deep_learning | `9b5a668ba2cb24708d35eb13f734f343be223bd0` | ROS integration reference |
| trt_pose | `6fa5f5d36c9be4bdf314838d840a82dd1f2960d3` | Build dependency |
| camera-capture | `44d4de4a27aeea9dfc23d084b88e498c50a3d199` | Upstream CMake dependency |

Training and container submodules retain their original gitlinks; they are intentionally
not initialized for the minimal inference baseline. `git submodule status` records this.
No submodule source has been intentionally modified in M0/M1.

| Work | Classification | Code | Acceptance |
|---|---|---|---|
| ONNX/TensorRT loading and inference | upstream_reused | `c/tensorNet.cpp`, `c/detectNet.cpp` | M1, see baseline report |
| TRT10 context/I/O initialization and shape repair | upstream_modified | `c/tensorNet.cpp`; commit `afee2497c7fef43eb8b86f1ad845fbe76a8c5dfe` | Original SIGSEGV + GDB retained; fixed image, USB and real-GPU probes pass |
| GStreamer USB camera input | upstream_reused | `utils/camera/gstCamera.cpp` | M1, see baseline report |
| CUDA conversion and normalization | upstream_reused | `utils/cuda`, `c/detectNet.cu` | No personal optimization claimed |
| Environment evidence collector | new | `projects/edgevision/tools/collect_env.py` | Real Jetson command records |
| Baseline runner and analyzer | new | `projects/edgevision/tools` | Real runs linked in baseline report |
| Project documentation and showcase | new | `projects/edgevision/docs`, `projects/edgevision/site` | Link and browser checks |
| Real GPU loader regression | new | `projects/edgevision/tools/trt_compat_probe.cpp`; commit `afee249` | Full and auxiliary-output scenarios execute on target GPU |
| Bounded queue / shared frame storage | new (personal source port) | `projects/edgevision/include/edgevision`, `src/frame`; exact donor hashes in `docs/core-provenance.json` | Windows 4/4; native Jetson sanitizer CPU-core tests 4/4 |
| READY-only frame queue and bounded TaskManager | new | `frame_queue.h`, `task_manager.h`, `src/task_manager.cc` | Generation, idempotency, logical timeout vs physical completion; no real camera/GPU executor claim |
| Typed common ControlRouter | new | `control_router.h`, `src/control_router.cc`, `test_control_router.cc` | Windows core 9/9, Jetson sanitizer suite 11/11; first-frame, stop/cancel, bounded startup/runtime recovery and generation contracts |
| Direct V4L2 and common control integration | new (personal source port + extensions) | `src/camera`, `v4l2_*.h`, `capture_probe.cpp`; donor hashes in `docs/capture-provenance.json` | Real short capture, slow/held consumers, missing/busy device; R2 37-cycle failure preserved, R3 100 cycles with 3 retries; R3 30min 53,999 frames; R4 real unplug recovery, R5 stop/replug passed; R8 direct-input/upstream DetectNet serial adapter verified; R10 shared task execution, real GPU cancellation/expiry/shutdown and joint USB recovery verified |
| Direct-input upstream DetectNet adapter | new adapter / upstream CUDA and detection reused | `upstream_detector.h`, `src/inference`, `capture_inference_probe.cpp` | R8 real 60s/1,802 inferences, same M1 engine; independent missing-model error, actual CUDA completion before lease return. No accuracy/async/performance claim |
| YUYV row layout and independent model state | new | `image_layout.h`, `ControlRouter::observe_model` | Windows 8/8, target sanitizer 10/10; padding/guard/truncation and owner/state separation |
| Common bounded execution backend | new | `execution_backend.h`, `upstream_executor.h`, `src/inference/upstream_executor.cc` | One shared TaskManager; R10 real in-flight deadline/cancel/stop/shutdown and model-failure tests; actual USB failure during pending GPU event, new-generation detection resumes |
| Static YOLOv8n adapter and regression | new adapter / upstream tensorNet reused | `upstream_yolo.cc`, `yolo_preprocess.cc`, `yolo_postprocess.h`, reference/probes; existing personal model artifact audited separately | M3 200-image same-input AP comparison, 24 byte-exact preprocessing cases, real video and shared-task retests; source snapshots and original R4 test failure retained in `evidence/2026-11-16-yolo` |
| Explicit GPU lifecycle acceptance injection | new test utility | `tools/gpu_acceptance_delay.cu`, executor probes | Disabled by default; real GPU outstanding-work observation, no CUDA optimization/performance claim |
| Bounded HealthMonitor | new | `health_monitor.h`, `src/health_monitor.cc` | Window capacity/time, unknown values, generation isolation, CPU latency samples; fixture and real capture telemetry, no GPU benchmark |
| Recovery acceptance probe | new | `tools/capture_recovery_probe.cpp` | Actual fault-to-first-frame and alive-after-stop observation; invalid R4 operator window retained, see `docs/m2-runtime.md` |
| Agent repository routing and domain skills | new | `AGENTS.md`, `agent.md`, `.agents/skills` | Eight scoped development skills; not a completed runtime VLM/Agent |
| Matched unchanged UVC build / runtime rollback | upstream_rebuilt; new verification tools | `tools/fetch_kernel_sources.py`, `build_uvc_module.py`, `verify_uvc_baseline.py` | M3 kernel gate: original srcversion/vermagic, 155 import CRCs; actual original/rebuilt/original captures |
| UVC frame and stream trace extension | upstream_modified (GPL driver patch) / new parser | `kernel/0001-uvc-frame-observability.patch`, trace tools | M4 two matrices, 172 import CRCs, actual private internal-recycle observations, 1,803-row real USB recovery correlation, loaded identity and actual stock rollback; see `docs/m4-uvc-trace.md` |
| Fused RGB preprocessing and bounded event pipeline | new kernel/adapter; upstream tensorNet reused | `cuda_letterbox.cu`, `gpu_yolo_pipeline.cc`, pipeline probes/matrix/analyzer | M5: 48 preprocessing cases, same 200-image AP gates, actual GPU intervals and shared-task lifecycle. Later 5 configurations ×3×300s, 646,305 completions with exact source/raw-row verification; resource comparison pending. Runtime P1 versus offline P2 limits in `docs/m5-gpu-pipeline.md` |
| ROS2 common runtime adapter | new / frozen ros_deep_learning reference retained | `projects/edgevision/ros2`, PreviewCache, explicit internal-record release, real acceptance tools | M6 real topics/services/Action GPU cancellation/deadline, slow subscriber, private bag/replay; build/install loader failure retained. Short four-group measurements are exploratory; formal windows pending |
| Local model-driven Agent | in progress; new shared tools/adapter, audited donor SDK/assets reused | `agent`, `apps/vlm_bridge.cpp`, AgentTools/VlmProcess/SnapshotStore and common ROS Action | R2 native 15/15, actual snapshot/same-frame detector/VQA/model restoration and physical shutdown. Model semantic planning still fails; 22-task/three-trace/resource gates remain. Actual source and original OOM/plan failures in `evidence/2026-11-16-agent-checkpoint`; cached engine export lineage is not fully reconstructed |

Personal commits are the commits after the frozen parent on `edgevision/v3.1`:
`git log 45da40a8..edgevision/v3.1 -- projects/edgevision UPSTREAM.md README.md`.
For each later source change, append its actual commit and evidence here.
