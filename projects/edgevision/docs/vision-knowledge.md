# Jetson · 机器人多模态视觉感知与操作理解知识清单

**2026-12-25 · perception-v2 · 42 个模块 · M0–M8 / J01–J15**　[项目路线](aerial-roadmap.md) · [J01 施工单](aerial-claude.md) · [验收台账](aerial-progress.md)

<a id="focus"></a>
## 三问与学习优先级

| 方向 | 关键词 | 模块 |
|---|---|---|
| Q1 环境与物体 | 实例、平面、遮挡、身份、深度、场景关系 | 13–15、19–20、32、37 |
| Q2 人的操作与任务结果 | 手部关键点、HOI、语言定位、完成判定、质检与示教 | 16–18、21–22、27、38–42 |
| Q3 端侧实时性 | UVC、CUDA、TensorRT、8GB、跨板、时钟、恢复 | 01–12、23–26、28–31、33–36 |

## 周日学习顺序 · 先修 → 实践

| 顺序 | 对应阶段 | 模块 |
|---|---|---|
| P0 · 01 | J01 双端数据与板端计时 | [01](#mod01) → [04](#mod04) → [11](#mod11) → [12](#mod12) → [02](#mod02) → [03](#mod03) |
| P0 · 02 | J02 成像与平面 | [13](#mod13) → [14](#mod14) → [15](#mod15) → [37](#mod37) |
| P0 · 03 | J03 人体与手部 | [16](#mod16) → [17](#mod17) → [18](#mod18) |
| P0 · 04 | J04–J05 物体与事件 | [19](#mod19) → [20](#mod20) → [21](#mod21) → [22](#mod22) → [38](#mod38) |
| P0 · 05 | J06 计时与外设 | [30](#mod30) → [34](#mod34) → [31](#mod31) |
| P0 · 06 | J07 接口与 J08 模型 | [07](#mod07) → [23](#mod23) → [24](#mod24) → [29](#mod29) |
| P0 · 07 | J09 视觉调度与实时性 | [05](#mod05) → [06](#mod06) → [33](#mod33) → [25](#mod25) |
| P0 · 08 | J10 历史引擎、模型优化和语义定位 | [08](#mod08) → [09](#mod09) → [26](#mod26) → [39](#mod39) → [27](#mod27) |
| P0 · 09 | J11 完成判定与数据闭环 | [40](#mod40) → [41](#mod41) |
| P0 · 10 | J14 故障恢复与长稳交付 | [10](#mod10) → [28](#mod28) |
| P1 | J12 空间、J13 机器人回放、通信选修 | [32](#mod32) · [42](#mod42) · [35](#mod35) · [36](#mod36) |
| P2 | J15 实物操作与策略 | [42](#mod42) |

## 跨项目去重

- RK3588 项目中已经学习过 · 通用 C/C++、Linux、V4L2、检测基础、跟踪、RKNN、RGA、MPP、DMA-BUF
- RK3588 独立专项 · 智能跟拍、构图、电子稳像、国产 SoC 与 BSP
- Jetson 专项 · 物体与手、操作状态、GPU 推理与 Qwen 模型优化、设备时序、具身片段与 SDK
- 当前状态 · M0–M8 历史工程与待验收项、J01 READY、其余 J / X 规划

## 一、Jetson V3.1 工程基础与待补验收 · M0–M8

<a id="mod01"></a>

### 01　Jetson Orin Nano 与 Tegra 计算平台（M0）

[collect_env.py](../tools/collect_env.py)　·　[板端基线](baseline.md)

- Jetson Orin Nano 8GB、Tegra Orin、JetPack、Jetson Linux（L4T）、R36.4.3、5.15.148-tegra
- Ampere GPU、SM 8.7、CUDA Compute Capability、CUDA Core、Tensor Core
- CPU 与 iGPU 共享 DRAM、Tegra 内存控制器 EMC、GR3D、板级功率轨
- nvpmodel、jetson_clocks、tegrastats、EMC_FREQ、GR3D_FREQ
- CUDA Driver API、CUDA Runtime API、libcuda、libcudart、TensorRT 运行库
- nvcc、PTX、SASS、Fatbin、sm_87、CUDA Device Link、cmake_device_link.o

<a id="mod02"></a>

### 02　TensorRT 10 引擎与加载器修复（M1 · M3）

[tensorNet.cpp](https://github.com/21Liujj/jetson-inference/blob/b0a7aaf689f49eaaae157bb496c076a7555c9a44/c/tensorNet.cpp)　·　[trt_compat_probe.cpp](../tools/trt_compat_probe.cpp)

- jetson-inference、jetson-utils、tensorNet、detectNet、SSD Fruit、UpstreamYolo
- nvonnxparser、IBuilder、INetworkDefinition、构建配置对象、buildSerializedNetwork
- IRuntime、deserializeCudaEngine、ICudaEngine、IExecutionContext、createExecutionContext
- tensorNet::LoadEngine、局部 context、成员 mContext、输出绑定前空指针、EV-GPU-001
- getNbIOTensors、getIOTensorName、getTensorIOMode、setTensorAddress、enqueueV3
- 旧版 bindings 数组、命名 I/O、executeV2 同步路径、CUDA Stream 提交语义
- Explicit Batch、SSD 非批次维度、copyDims、Dims3 补位、辅助输出索引
- 引擎缓存命中、实际载入的 Plan、GPU 架构兼容、Plugin 依赖、EV-GPU-002
- FP16 Builder Flag、FP32 I/O、静态 Batch 1、YOLO 单输出 `[1,84,8400]`、TRT 同框匹配

<a id="mod03"></a>

### 03　C++ 任务管理与 GPU 完成确认（M2）

[task_manager.cc](../src/task_manager.cc)　·　[upstream_executor.cc](../src/inference/upstream_executor.cc)

- ControlRouter、单一 poll 所有者、TaskManager、ExecutionBackend、UpstreamExecutor
- request_id 幂等重试、task_id、请求内容冲突、任务历史容量、release_terminal
- 受理回执、有效首帧 RUNNING、observe_model、采集状态与模型状态分离
- slot epoch、采集会话代次、GPU 在途帧租约、跨会话结果失效
- execution_pending、逻辑取消、CUDA 完成事件、物理执行槽归还、collect
- 停止请求优先级、GPU 挂起期间拔插、重开代次跳变、新会话首个有效检测
- GPU 延迟注入、完成状态未知、Worker 退出边界、shutdown_complete

<a id="mod04"></a>

### 04　L4T 内核与 USB Video Class 追踪（M3 · M4）

[UVC 追踪补丁](../kernel/0001-uvc-frame-observability.patch)　·　[parse_uvc_trace.py](../tools/parse_uvc_trace.py)

- Linux_for_Tegra、public_sources.tbz2、kernel_src.tbz2、uvcvideo.ko、运行模块 GNU Build ID
- 导入符号 CRC、srcversion、sig_enforce、内核 taint、系统原版模块回退核验
- UVC VideoControl、VideoStreaming、USB Interface、USB Endpoint、URB、等时传输、批量传输
- UVC Payload Header、UVC FID、EOF 位、ERR 位、帧边界重组、异步复制的最后引用
- uvc_queue.c、uvc_video_start_streaming、uvc_queue_buffer_requeue、断连取消
- edgevision_uvc:uvc_frame、edgevision_uvc:uvc_stream、UVC 私有 state/error、reason 0/1/2
- USB 物理路径、video minor、内核 stream_id 与用户会话代次映射、跨流序号复用
- 损坏帧内部回收、未交付 vb2 的帧、取消归还、READY 替换归因
- 独立 tracefs instance、追踪丢失与配对歧义、stock / trace-off / trace-on

<a id="mod05"></a>

### 05　CUDA 执行模型与融合预处理（M5）

[cuda_letterbox.cu](../src/inference/cuda_letterbox.cu)　·　[M5 流水线](m5-gpu-pipeline.md)

- SIMT、SM、Warp 线程束、Warp Scheduler、Thread Block、CUDA Grid、Occupancy
- blockIdx、blockDim、threadIdx、全局线程索引、越界线程、Warp 分支发散
- Global Memory、Shared Memory、Bank Conflict、Register Pressure、Register Spilling
- Coalesced Access、内存事务、平面连续写入、相邻线程访存跨度
- rgb_letterbox_kernel、每线程一个输出像素、256 线程块、跨通道平面偏移
- 半像素中心采样、边界像素钳位、`__float2int_rd`、`__float2int_rn`、round-to-even
- RGB8 到 FP32 CHW 单核写出、GPU→CPU→GPU 往返消除、插值一字节偏差与检测翻转
- Kernel Launch、cudaGetLastError、异步执行错误、同步点错误定位

<a id="mod06"></a>

### 06　CUDA 内存路径、双流依赖与流水线（M5）

[gpu_yolo_pipeline.cc](../src/inference/gpu_yolo_pipeline.cc)　·　[analyze_gpu_profile.py](../tools/analyze_gpu_profile.py)

- cudaMalloc、cudaFree、Pageable Host Memory、Pinned Host Memory、cudaHostAlloc
- cudaHostAllocMapped、cudaHostGetDevicePointer、设备别名、Mapped FP32 输出
- Unified Virtual Addressing、Managed Memory、concurrentManagedAccess、Host Register 能力
- cudaMemcpyAsync、H2D、D2H、Pinned→Device 与 Mapped 输入对照
- 默认流语义、cudaStreamNonBlocking、预处理流、推理流、跨流依赖
- cudaEventRecord、cudaStreamWaitEvent、cudaEventQuery、cudaErrorNotReady、cudaEventElapsedTime
- GpuYoloPipeline、Free / Prepared / InFlight、P1 单槽运行时、P2 双槽离线对照
- 单 ExecutionContext 重绑定屏障、输出回读完成、cudaStreamSynchronize、cudaDeviceSynchronize
- Nsight Systems、NVTX Range、GPU Kernel 时间线、拷贝引擎占用、有效重叠区间
- Nsight Compute（扩展）、SM 利用率、Warp Stall、DRAM 吞吐、Roofline

<a id="mod07"></a>

### 07　ROS 2 Humble 通信与执行器（M6）

[edgevision_node.cpp](../ros2/edgevision_ros/src/edgevision_node.cpp)　·　[M6 ROS 2](m6-ros2.md)

- rclcpp、rclpy、ament_cmake、colcon、ROS Overlay、install 前缀、旧动态库误加载
- edgevision_interfaces、edgevision_ros、edgevision_bringup、rosidl、Launch、参数服务
- ROS Graph、RMW、DDS 自动发现、ROS_DOMAIN_ID、ROS Topic、ROS Service、ROS Action
- Executor、Callback Group、MutuallyExclusive、Reentrant、GPU Worker 与回调隔离
- SensorDataQoS、Best Effort、Reliable、Keep Last、History Depth、QoS 兼容性
- sensor_msgs/Image、vision_msgs/Detection2DArray、diagnostic_msgs、PreviewCache
- detection_image 与检测框同源配对、Header.frame_id 坐标系、capture_frame_id 图像编号
- SetCapture、GetStatus、RunInspection、Action Goal / Feedback / Result / Cancel、Action 终态
- rosbag2、配对话题回放、慢订阅者隔离、自动检测与外部 Action 竞争

<a id="mod08"></a>

### 08　EdgeQwen SDK 与 TensorRT Edge-LLM（M7）

[vlm_bridge.cpp](../apps/vlm_bridge.cpp)　·　[prepare_vlm_assets.py](../tools/prepare_vlm_assets.py)

- edgevision_vlm_bridge、edgeqwen::Runtime、libedgeqwen_runtime.a、libedgellmCore.a
- EDGELLM_PLUGIN_PATH、libNvInfer_edgellm_plugin.so、子进程插件搜索路径、EV-VLM-001
- qwen3_vl_text、llm.engine、visual.engine、独立 FP16 Embedding 表、缓存引擎导出谱系
- processed_chat_template、domain_lora_v1_merged 来源标记、基座权重与实际 Engine 身份
- Paged KV、past_key_values_0、max_kv_cache_capacity、max_kv_pool_pages、Profile 不匹配
- 可选 Action Expert、action.engine 软链接、视觉引擎重复加载、assets-r3 排除项
- Runtime::warmup、解码 CUDA Graph 捕获、Runtime::generate、handleRequest、跨请求累计统计
- VlmProcess、posix_spawn、独立进程组、JSONL 单图协议、READY 握手、waitpid 回收

<a id="mod09"></a>

### 09　视觉 Agent 与模型切换故障（M7）

[agent_tools.cc](../src/agent/agent_tools.cc)　·　[runner.py](../agent/edgevision_agent/runner.py)

- SnapshotStore、快照回放、snapshot_id、同图检测与问答、快照淘汰失效
- AgentTools、AgentRunner、registered-tool-id-v2、单 Token 工具编号、主机注册参数
- planning_prompt、validate_choice、tool_arguments、已完成操作、快照前置依赖
- get_status 重复调用、AGENT_STEP_BUDGET、start_capture 误选、STATE_CONFLICT、过早 finish
- 工具格式合法性、工具选择正确性、语义目标完成度、回答依据一致性
- PlanTool / DescribeSnapshot、Detector 销毁、CUDA Primary Context、cudaDeviceReset、malloc_trim
- global_oom、OOM 触发进程与被杀进程、edgevision_node、MemAvailable 低谷、SwapFree 变化
- Detector 卸载至 READY、READY 至有效新检测、采集推进与检测发布停滞、EV-VLM-002、EV-VLM-003
- 22 项固定任务、模型驱动组、真实 API 负例组、传输夹具、三条完整调用轨迹

<a id="mod10"></a>

### 10　设备服务与远程预览（M8 · 待实施）

[V3.1 施工方案](spec/construction-plan-v3.1.md)　·　[health_monitor.cc](../src/health_monitor.cc)

- EdgeVision 实时控制台、Web 到 ControlRouter、浏览器断开与相机会话独立
- RTSP 会话、RTP 时间戳、Orin Nano 编码能力核验、低帧率软件预览、预览干扰
- HealthMonitor、有效采集心跳、推理完成心跳、模型加载故障与相机断流分诊
- systemd Unit、启动自检、服务就绪条件、有界重启、模型路径与现有服务冲突
- 快照与报告空间水位、日志轮转、非必要保存降级、30 分钟 / 2 小时 / 12 小时整机验收

## 二、双端数据与相机几何 · J01–J02

<a id="mod11"></a>

### 11　固定输入、双端回放与真值（J01）

[项目索引](aerial-data.md)

- 场次 ID、样本 ID、原始字节、RGB 哈希、标签版本、同图回放
- 空桌负例、单物体、同类双实例、手部遮挡、授权与脱敏
- M3 合约、CPU FP32、5070 实际执行、Jetson FP16、逐层输出
- 参考一致性、真值准确性、一对一匹配、空检测、未知标签

<a id="mod12"></a>

### 12　时钟与逐帧复算（J01）

[项目索引](aerial-metrics.md)

- CLOCK_MONOTONIC、V4L2 buffer flags、SOE / EOF、host_dq_ns、completed_mono_ns
- session、generation、frame_id、sequence 回绕、设备缺口、终态守恒
- 最近秩分位数、全窗与稳态、完成吞吐、最长空窗、滚动窗口
- 首帧冷启动、预热截断、时钟域、负延迟、资源采样频率

<a id="mod13"></a>

### 13　成像与数据质量（J01–J02）

[项目索引](aerial-data.md)

- UVC 协商、曝光响应、白平衡漂移、焦距锁定、快门与运动模糊
- 滚动快门、LED 条纹、明暗相位、色彩矩阵与取值范围
- 指尖像素尺度、视场覆盖、相机高度、畸变边界、场景分桶

<a id="mod14"></a>

### 14　相机内参与坐标约定（J02）

[项目索引](aerial-robotics.md)

- 针孔模型、焦距、主点、内参矩阵、径向畸变、切向畸变
- 棋盘角点、亚像素定位、张正友标定、重投影误差、视角留出
- 相机光学系、图像系、桌面系、齐次坐标、SE(3)、旋转矩阵、四元数

<a id="mod15"></a>

### 15　桌面平面定位（J02）

[项目索引](aerial-robotics.md)

- 单应矩阵、DLT、RANSAC、逆投影、共线退化、点序
- 内外参版本、去畸变、尺度换算、桌面有效域、校准漂移
- 留出控制点、毫米误差、离面视差、不确定性、失效回退

## 三、手部、物体与交互 · J03–J05

<a id="mod16"></a>

### 16　掌框与旋转裁剪（J03）

[项目索引](aerial-decisions.md)

- 掌心检测、手框扩张、旋转角、仿射变换、透视区别
- 旋转 ROI、边界填充、中心对齐、左右镜像、关键点逆映射
- 跨帧裁剪复用、遮挡重检、双手交叉、变换往返误差

<a id="mod17"></a>

### 17　人体与精细手部姿态（J03）

[项目索引](aerial-decisions.md)

- YOLOv8n-Pose、全身 17 点、OKS AP、MediaPipe Hand Landmarker、RTMPose-Hand、One Euro Filter、相位滞后
- 21 点骨架、腕点、MCP / PIP / DIP、指尖、手性与可见性
- 坐标回归、热图、soft-argmax、置信度、遮挡损失掩码
- 归一化尺度、PCK、指尖误差、静态抖动、丢失率、手性混淆

<a id="mod18"></a>

### 18　模型训练与数据回流（J03–J05）

[项目索引](aerial-data.md)

- PyTorch Dataset、采样权重、关键点翻转映射、遮挡增强
- 迁移学习、冻结解冻、多任务损失、训练曲线、随机种子
- Label Studio、人员隔离、场景留出、复核分歧、困难负样本、测试泄漏

<a id="mod19"></a>

### 19　桌面实例分割（J04）

[项目索引](aerial-decisions.md)

- RTMDet-Ins-tiny、动态掩膜卷积、实例与语义、掩膜解码与裁剪、掩膜分支算子回退
- 上采样、阈值顺序、轮廓、质心、支撑面锚点、反光与粘连
- mask IoU、边缘误差、可见区域、遮挡恢复、实例 ID 交换

<a id="mod20"></a>

### 20　手与物体空间关系（J04–J05）

[项目索引](aerial-indoor.md)

- 指尖到选择区距离、点到掩膜距离、候选间隔、双目标歧义
- 手物相对运动、交叠与接触、桌面锚点、遮挡推断、可观测性
- 同类实例归属、手与目标一对一匹配、身份有效期、待确认

<a id="mod21"></a>

### 21　手势与时序建模（J05）

[项目索引](aerial-decisions.md)

- 腕点归一化、骨长、关节角、速度、缺点掩码、时间重采样
- 因果窗口、停留滞回、冷却、滑动窗口、TCN、GRU
- 确认、取消、擦过、悬停、拿取、放回、提前触发、未来帧泄漏

<a id="mod22"></a>

### 22　交互事件与评分（J05）

[项目索引](aerial-metrics.md)

- 事件区间、意图、真值实例、证据帧、唯一提交、取消优先
- 事件级一对一匹配、按时选对率、重复提交、拒绝率、误触发每小时
- 事件决策延迟、无效操作、长负例、错选根因、规则与时序消融

## 四、开发接口与端侧部署 · J07–J11 / J14

<a id="mod23"></a>

### 23　C++ SDK 与 ROS 2 交付（J07）

[项目索引](aerial-job-extensions.md)

- 结果结构版本、帧和事件生命周期、取消语义、错误码、回调退出
- 独立 CMake 消费者、节点适配、诊断、launch、RViz、rosbag2
- 标定 ID、frame_id、时间质量、慢订阅、重放一致性

<a id="mod24"></a>

### 24　TensorRT 编译、算子与精度选择（J08）

[模型与上游选型](aerial-decisions.md)　·　[M3 数值对照](m3-model.md)

- TensorRT Network Definition、Optimization Profile、MIN / OPT / MAX、维度约束、Shape Tensor
- IBuilderConfig、MemoryPoolType::kWORKSPACE、Workspace 上限与 Tactic 候选集
- Tactic 选择、Timing Cache、Tensor Format、Reformat 层、Tensor Core 适配
- Engine Inspector、Layer Information、trtexec 层级剖析、实际执行精度、融合边界
- TensorRT 显式 Q/DQ 传播、量化边界重排、浮点子图、精度切换的格式转换代价
- 不支持算子的图替换、IPluginV3 候选、Plugin Creator、序列化字段、插件注册
- 中间输出插桩与融合扰动、定位首个偏差层、小尺度指尖丢失、掩膜覆盖退化、边界错位

<a id="mod25"></a>

### 25　CUDA 多模型调度与视觉连续性（J09）

[upstream_executor.cc](../src/inference/upstream_executor.cc)　·　[edgevision_node.cpp](../ros2/edgevision_ros/src/edgevision_node.cpp)

- P1 运行时与 P2 在线候选、单上下文串行入队、多上下文驻留成本、跨模型显存峰值
- 视觉检测常驻、分割与关键点错峰、语义复核按需准入、模型资源预算表
- `TaskManager::active_`、`goal_reserved_`、自动检测提交条件、长 Action 阻塞、实时检测保留时隙候选
- cudaStreamCreateWithPriority、已运行 Kernel 的抢占限制、跨进程 CUDA Context 竞争
- 长 Kernel 阻塞、分块 Prefill 候选、逐 Token 调度边界、handleRequest 调用粒度
- 候选 GPU 算子 · 掩膜解码与上采样融合、关键点回映、旋转裁剪、局部补检批处理
- 检测发布最长空窗、语义任务期间有效检测频率、事件超期、感知延迟注入、错过可见窗口
- 算力争用与 EMC 带宽争用、驻留空闲开销、并发复核干扰、单位成功任务能耗

<a id="mod26"></a>

### 26　Orin 8GB 上的 Qwen 引擎与内存预算（J10）

[build_vlm_bridge.py](../tools/build_vlm_bridge.py)　·　[prepare_vlm_assets.py](../tools/prepare_vlm_assets.py)

- Qwen3-VL-2B-Instruct、历史引擎身份核对、TensorRT Edge-LLM 模型支持矩阵、目标架构构建
- 语言主干 INT4 AWQ、视觉编码器 FP16、分组权重量化、显著通道保护、LM Head 精度选择
- 模型权重与独立 Embedding 常驻量、运行时张量、共享执行工作区、加载瞬时峰值
- 分组查询注意力（GQA）的 KV 头数、Head Dimension、逐层 K/V 字节数、分页粒度、尾页浪费
- 输入长度与总序列容量、图像占位长度、输出预留、4096 / 2048 / 1024 容量候选、引擎重建
- 单次请求分段计时、进程拉起、双引擎反序列化、预热握手、首个有效回答、切回后新检测
- 串行卸载基线、双模型空闲共驻、预热驻留与按需计算、短时保温窗口、资源不足拒绝
- 共享内存余量准入、上下文所有者审计、跨模型在途对象、VLM 子进程异常回收、检测连续性回归

<a id="mod27"></a>

### 27　语言定位、视觉证据与隔离（J10 · P0）

[项目索引](aerial-vlm.md)

- Qwen3-VL-2B、EdgeQwen、同帧快照、证据引用、结构化输出
- 工具白名单、任务状态、重复调用、无效回答、超时与迟到丢弃
- Visual Grounding、候选编号、属性与空间指代、歧义拒答、回答覆盖率、复核净收益、检测器恢复、首次新检测

<a id="mod28"></a>

### 28　稳定性与独立交付（J14）

[项目索引](aerial-experiment.md)

- 场景留出、版本封存、逐事件复算、业务回退、复核错误分类
- 断流、积压、热降频、内存漂移、设备重启、首个新结果
- 30 分钟、2 小时、12 小时、发布清单、可复现实验卡、演示证据

## 五、跨平台、下位机与可选空间能力

<a id="mod29"></a>

### 29　同源模型的板端对照（X01）

[跨平台协议](aerial-cross-platform-ai.md)

- X01-A · YOLOv8n-Pose、P3b、xy / conf 分头、OKS AP、dev64、eval500、独立校准清单
- X01-B · Qwen3-VL-2B-Instruct、checkpoint、processor、视觉 token、生成参数、跨端回答一致性、同源真机证据
- ONNX 参考、RKNN 与 TensorRT 分支、预处理张量、原始输出、后处理逐层对齐
- 精度容差、算子回退、实际执行精度、同平台配对、任务质量与资源归因

<a id="mod30"></a>

### 30　STM32F407 光学计时（J06）

[项目索引](aerial-robot-comms.md)

- 时钟树、预分频、定时器分辨率、计数回绕、扩展计数
- LED 边沿、亮暗 ROI、相机相位、刺激编码、T0 / T1、空刺激
- 同板往返、触发丢失、重复回执、最坏抖动、仪器对照

<a id="mod31"></a>

### 31　Linux 与 MCU 时钟配对（J06–J07）

[项目索引](aerial-robot-comms.md)

- boot_id、序号、tick、主机单调时钟、双向采样、偏移与漂移
- 往返不对称、拟合残差、映射有效期、复位换代、超时重连
- 可选 IMU、采样中断、帧与惯性数据配对、时间质量标志

<a id="mod32"></a>

### 32　单目与公开 RGB-D 回放（J12 · P1）

[项目索引](aerial-manipulation.md)

- RGB-D、彩深配准、无效深度、点云、PnP、ICP、6DoF
- 对称目标、位姿真值、ADD-S、手眼标定、外参误差
- Depth Anything V2 Small、相对深度、尺度歧义、TUM RGB-D、体素降采样、RANSAC 平面、FoundationPose

## 六、岗位专项

<a id="mod33"></a>

### 33　Linux 实时性与系统性能（J01 / J09 / J14 · P0）

[项目索引](aerial-metrics.md)

- UVC IRQ、调度唤醒、抢占、优先级反转、队列背压、CPU 亲和性
- perf、ftrace、Nsight Systems、CUDA 时间线、tegrastats、热稳态
- 采集竞争、推理积压、日志扰动、尾时延、恢复耗时、负载矩阵

<a id="mod34"></a>

### 34　真实外设与驱动（J06 · P0）

[项目索引](aerial-robot-comms.md)

- termios、TTY、串口收发、UART DMA、IDLE、环形缓冲、粘包与截断
- FreeRTOS 队列、中断优先级、任务栈水位、资源溢出
- 端序、消息长度、CRC 测试向量、重同步、串口断连、逻辑分析仪

<a id="mod35"></a>

### 35　ROS 2 底层通信（J07 / J09 · P1）

[项目索引](aerial-job-extensions.md)

- RMW、DDS 发现、QoS 匹配、可靠性、历史深度、Deadline、Lifespan
- Executor、Callback Group、进程内传递、序列化、慢订阅者
- 直连与节点路径、发布耗时、接收抖动、回调堆积、时钟误差

<a id="mod36"></a>

### 36　工业通信选修（J06 后 · P1）

[项目索引](aerial-robot-comms.md)

- CAN 控制器与收发器、SocketCAN、仲裁、终端电阻、总线错误
- Modbus RTU 寄存器映射、静默间隔、超时重试
- EtherCAT 主从、过程数据、分布式时钟、模拟与实物验收

## 七、从视觉几何到任务理解

<a id="mod37"></a>

### 37　已知尺度的空间定位（J02）

[几何](aerial-robotics.md)

- ArUco、AprilTag、角点顺序、标记边长、SolvePnP、RANSAC、正深度、共面多解
- 相机系、世界系、旋转矩阵、欧拉角、四元数、齐次变换、SE(3)、尺度与真值

<a id="mod38"></a>

### 38　场景关系与连续操作（J04–J05）

[手物事件](aerial-task.md)

- Grounding DINO、MobileSAM、开放词汇、伪标签复核、实例图、区域包含、左右关系、坐标系
- Kalman、匈牙利匹配、代价门限、遮挡记忆、共运动、身份切换、HOI
- 接近、拿取、移动、放置、撤回、FSM、因果 TCN、膨胀卷积、感受野、事件 F1

<a id="mod39"></a>

### 39　Qwen 模型级优化（J10）

[优化矩阵](aerial-vlm.md)

- ViT、视觉编码器、视觉投影、位置编码、DeepStack、多尺度特征、视觉 token 筛选与合并
- INT4 AWQ、层敏感性、精度恢复、有效权重字节、LoRA、同预算消融、算子回退
- Prefill、Decode、TTFT、输出上限、截断、KV 容量、引擎规格重建、模型与调度分项

<a id="mod40"></a>

### 40　任务完成与拒答（J11）

[任务判定](aerial-task.md)

- 语言目标、候选 ID、轨迹连续性、起止约束、区域边界、稳定窗、证据有效期
- Success Detection、错拿、短暂穿越、误报完成率、漏报、正确拒答率、覆盖率

<a id="mod41"></a>

### 41　具身数据质检与难例回流（J11）

[数据约定](aerial-data.md)

- Episode、动作切片、时间 IoU、边界偏差、冻结、模糊、曝光、遮挡、时钟漂移、关键点缺失
- 自动标注、人工抽检、误剔率、检出率、数据谱系、轨迹级隔离、难例回流、MCAP

<a id="mod42"></a>

### 42　机器人示教回放与实物扩展（J13 · P1 / J15 · P2）

[公开数据与平台](aerial-manipulation.md)

- J13 · DROID、RoboReward、LeRobot、腕部与外部视角、观察与动作对齐、原始等级、域偏移、前缀评测
- J15 · 手眼标定、视觉引导、行为克隆、ACT、VLA、执行反馈、人工接管、实物成功率
