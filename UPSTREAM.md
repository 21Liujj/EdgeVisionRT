# Upstream & contribution ledger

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
