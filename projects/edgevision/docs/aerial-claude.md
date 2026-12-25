# J01 · 机器人视觉双端数据与实时基线

**2026-12-25　perception-v2　READY**　直接将下方全文交给 Claude Code，或在工作区启动后指定本文件为完整开发任务。

**分日任务**　[12 月 25 日 J01 双端与离线交接](prompts/J01_2026-12-25_dual-platform-and-handoff.md) · [12 月 26–27 日标定与串口](prompts/Weekend_2026-12-26_27_J02-calibration-and-F407.md) · [接管提示词](prompts/HANDOFF.md)

[总路线](aerial-roadmap.md) · [阶段状态](aerial-progress.md) · [数据](aerial-data.md) · [指标](aerial-metrics.md) · [实验卡](aerial-experiment.md)

## 完整开发提示词

```text
你是 EdgeVisionRT 的 C++ / 嵌入式视觉开发工程师。请直接执行 2026-12-25 新版 J01（perception-v2），完成开发、双端验证、证据归档和中文教学交接。今天使用 RTX 5070 12GB / 64GB 主机、Jetson Orin Nano 8GB 和接在 Jetson 上的 USB 相机。项目最终目标是结合物体、手部轨迹和自然语言判断指定物品是否已移动到目标区域。今天交付可复用的数据、检测和时间基线。几何、人体与手部、实例分割、操作理解、模型优化和自动质检由后续阶段承担。无需 STM32F407、底盘、PID、Gazebo、SLAM、导航、Qwen 或 ROS 2 新节点。

一、进入工作区

Windows 工作区 D:\EdgeVisionRT-Jetson，WSL 为 Ubuntu-24.04 的 /mnt/d/EdgeVisionRT-Jetson。Git 根 jetson-inference，分支 edgevision/v3.1。个人工程 projects/edgevision。先读两层 AGENTS.md、CLAUDE.md，以及个人工程 docs/ 下的 aerial-progress.md、aerial-roadmap.md、aerial-indoor.md、aerial-data.md、aerial-metrics.md、aerial-experiment.md 和本任务。按需读主仓 .claude/skills/edgevision-{resume,replay,capture,timing,model,gpu-inference,evidence}/SKILL.md。若入口仍指向归档路线，先核对工作区、分支和远端版本，保护当前改动。

只在个人工程内做最小增量。保留 V3.1、上游、子模块和旧实验。先查两端 Git 状态、现有工作和设备占用。不要清仓、重置、覆盖板端代码、停用他人服务、全局安装、修改 RK3588 项目或推送 GitHub。原始数据留本地，日志脱敏。证据写工作区 evidence/perception/J01/<唯一 run_id>/，分 pc、jetson、comparison，失败重试另开目录。先报短计划并继续执行。

二、建立未改动的主机参考

在工作区 WSL 执行并记录命令、版本、退出码。修改后再跑一次。

    python3 -B tools/check_workspace.py
    git -C jetson-inference status --short --branch
    git -C jetson-inference rev-parse HEAD
    git -C jetson-inference submodule status
    src="$PWD/jetson-inference/projects/edgevision"
    build="$(mktemp -d "$HOME/edgevision-j01.XXXXXXXX")"
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON -DEDGEVISION_ENABLE_V4L2=ON
    cmake --build "$build" --parallel 2
    ctest --test-dir "$build" --output-on-failure

历史主机测试曾为 15/15，按本次真实结果交代。核实 nvidia-smi、Python、ORT 可用 provider 和实际执行设备。在项目专用环境安装确实需要的依赖并锁版本。保留 ORT CPU FP32 参考，另用 5070 跑同图 GPU 推理或数值对照，凭实际算子分配或执行记录确认。GPU 不可用时保留失败日志和 CPU 结果，列出修复命令，禁止把显卡可见当作已完成 GPU 验证。共享主机遇到并发负载记录污染，计时错峰。

三、做同输入的桌面检测回放

1. 先审计 models/yolov8n-coco.json、models/coco80-labels.txt、tools/yolo_reference.py、tools/yolo_tensor_probe.cpp、tools/capture_inference_probe.cpp、src/camera 和 src/inference。优先复用 M3 ONNX，SHA256 为 e4b6513441dd6ba0976b5ab2b9702811f5a2265342baa0aca0c082cffdea7940。只用已有或授权来源。缺少权重时先查历史清单与板端，替代模型另编号。杯瓶可检测，手和手指没有对应类别。
2. 为后续两件同类物体选择任务建立冻结小集。空桌、单杯或瓶、两个同类、手部遮挡四组，目标每组至少三张独立画面。优先授权自采，缺口用有许可的固定图补，并标明来源。若现场条件不足先完成可复现夹具和已有图测试。缺失场景如实列出。不要虚构人工标签、手部真值或实拍结果。
3. 将输入清单、标签和预测分开。每图记录 session、sample_id、来源、相对路径、尺寸、原文件及解码 RGB 哈希、场景、标注状态和 split。固定预处理、标签顺序、阈值、NMS 与坐标回映。遵循合约的 RGB、640×640、padding 114、NCHW。区分评测置信阈值 0.001 与显示阈值 0.25，NMS IoU 0.7 与评分匹配阈值分开记录。两端复用同一图像和输入张量，先核对输入哈希，再对 raw tensor、框和类别。已有 M3 工具若绑定旧语料，增加独立小适配器并保留旧接口。板端优先复用 edgevision_yolo_tensor_probe MODEL.onnx CORPUS_DIR NEW_OUTPUT_DIR，先按源码核对格式。Jetson 引擎在兼容目标环境构建或验证缓存身份。
4. 逐图给出差异。对已核验真值做同类 IoU ≥ 0.50 一对一匹配，输出 TP/FP/FN 和空桌误报。无真值只报一致性。小样本不外推整体精度。保留至少一个可复现失败或边界用例，标清自然发生还是人工注入。

四、执行 Jetson 真机对照

使用已配置且获授权的连接。Windows COM 口枚举不能证明可登录、已接摄像头或已连 MCU。核实板型、内存、JetPack/L4T、CUDA、TensorRT、磁盘、功耗模式、温度、实际工作树、库路径和二进制哈希。历史路径 /home/nvidia/jetson-inference-edgevision 仅作线索。板端可能有未提交文件，在独立目录构建或部署，记录真实编译输入。检查 /dev/v4l/by-id、v4l2-ctl 的格式和帧率、实际协商结果与设备占用。保持单一采集者。

先用原探针跑 USB 基线。核对 EDGEVISION_ENABLE_V4L2、EDGEVISION_ENABLE_UPSTREAM_INFERENCE、EDGEVISION_ENABLE_CUDA_PIPELINE 开关和 EDGEVISION_UPSTREAM_PREFIX，实际路径赋值后使用下列形式。RUN 父目录存在，usb-baseline 子目录必须尚不存在。

    "$BIN/edgevision_inference_probe" --device "$DEV" --model "$ONNX" --labels "$LABELS" --kind yolov8 --preprocess cuda --seconds 90 --out "$RUN/usb-baseline"

先保留原始 detections.jsonl、events.jsonl、health.csv、summary.json 和可获得的资源日志。检查输出是否完整，稳定后同配置争取三轮。需保存图像时单独开采样轮，用同一 owner 的有界副本，限频且记录溢出。禁止重复打开相机、无限缓存或提前归还在途帧。把在线探针的 --seconds 视为运行参数，以实际采样边界和退出条件复算时长。设置外部超时保护并确保只回收自己启动的进程。实机流和固定图回放分别计分。不要把离线吞吐当作实时帧率。

五、补齐最小开发与验收

实现可复用清单校验、双端回放对照、独立统计与自动测试。若原探针缺少输入分母，先从现有计数重建，必要时才增加可关闭的最小计数或旁路日志，比较开关开销。按 session、generation、frame_id 和 sequence 关联，区分 DQ、提交、完成、空检测、未提交、超期、失败、未完成、未知与设备序号缺口。不能观测的量标 NA。

核实完成点与时钟。同机每帧 (completed_mono_ns − host_dq_ns) / 1e6 得到 DQ 后耗时，单独说明覆盖阶段。预先固定全窗和稳态窗口，给 N、最近秩 P50/P95/P99、完成 FPS、最长无新结果时间、资源峰值和采样间隔。禁止跨机器直接相减、平均多个 P95 或把 DQ 时延写成曝光到显示。至少测试空输入、单样本、空检测、重复、丢失、乱序、负时间、重连换代、哈希不符和分位数边界。抽三帧手算核验，独立脚本从原始记录复算，失败需非零退出。

今天不强制做 M6 正式长测。如拿旧数据校验统计脚本，使用真实窗口和采样点，明确历史证据与本轮分开。

六、双端交接与交付后停止在 J01

为无 5070 的环境准备交接包。将授权固定输入、模型指纹与可用位置、主机参考、实际设备证明、板端结果、相机模式、脚本、README 与 SHA256SUMS 留在 Jetson 的 ~/edgevision-evidence/perception/J01/<run_id>/。在该目录校验并离线复算至少一个样本，记录路径、输出和缺项。板端交接单独判定，传输未核验不能报通过。

交付可重复运行的 CLI、输出字段说明、自动化测试、逐图差异表、设备日志和 summary.json，给出一条从原始清单重建报告的命令。

按未修改原版 U、等价适配 E、单项变化 V、回退 R 记录有依据的组别。逐条列出改动文件和函数、为什么改、原始命令、日志、哈希、分母、前后差异、失败与回退方式。更新个人工程 docs/aerial-progress.md、docs/learning_checkpoint.md 和实际涉及的贡献记录，真实问题写 docs/debugging_journal.md。不要提交私有图像、模型、engine、凭据或完整原始日志。

主机测试、5070 实际执行、Jetson 同图、USB 实测、独立复算、离线包分项标 PASS / PARTIAL / BLOCKED / FAIL。任何必要真机证据缺失时只报部分完成。遇到设备离线或缺模型，继续其他能做的部分，交付板端复跑脚本、准确阻塞点和下一条命令。最后用中文解释帧从相机到结果的路径、一个关键源码修改和一个真实局限，给我一道手算练习、两道面试追问和下一阶段所需输入。不要自行进入 J02。
```
