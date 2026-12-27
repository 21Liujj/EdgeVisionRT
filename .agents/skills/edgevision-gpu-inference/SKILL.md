---
name: edgevision-gpu-inference
description: Jetson TensorRT 调用、CUDA 融合预处理、显存复用与异步性能核查。
---

# GPU 推理

以下路径相对 `projects/edgevision/`。量化查 `edgevision-quantization`，逐帧策略查 `edgevision-scheduling`。

- 实机入口 `src/inference/upstream_detector.cc`，上下文绑定查 `src/inference/upstream_yolo.cc`。沿用已修复的上游 tensorNet。M1 SSD 兼容修复和 M2 默认流同步执行只作历史对照。
- `src/inference/cuda_letterbox.cu` 将 RGB8 双线性缩放、114 填充、HWC 转 FP32 CHW 和归一化融合。YUYV 转 RGB 属于上游，当前检测后处理仍由 CPU 完成。
- `src/inference/gpu_yolo_pipeline.cc` 预分配 1–3 槽，比较页锁定异步复制与映射输入。生产者、预处理、推理通过事件串联。单上下文重绑地址前等上次物理完成，收取输出后复用槽。
- 超时或取消保留在途缓冲和 lease。不可恢复错误交给工作进程处理。实机执行器用 P1 单槽，P2 双槽只验过独立回放。
- `docs/m5-gpu-pipeline.md` 的离线 P1/P2 页锁定路径为 129.716/192.682 图每秒，P2 的 P99 增加约 24.5%。Nsight Systems 观测到核重叠，访存带宽与缓存命中需另测。
- J01 固定输入 `trtexec --useCudaGraph` 吞吐提高 12.67%，见 `docs/j01-coco-full.md`。切帧、地址复用、异常恢复与全量精度尚需在图重放路径验证。
- J04 分割后处理查 `tools/j04_optimize.py`。同 200 图 e0 对 gpu-pre，排除 JPEG 解码的整帧 P95 409.6 → 29.5 ms，报告同时列出 AP、实例分歧、RSS 与功耗。
- Jetson 构建参数见 `docs/m5-gpu-pipeline.md` 末节，核对上游前缀、nvcc 和 SM87。先用 `tools/cuda_preprocess_probe.cpp` 对照 `models/cuda-preprocess-gates.json`，再用 `tools/run_gpu_matrix.py` 比性能。
- 固定输入、引擎哈希、功耗模式和预热，分别记录完成延迟、吞吐与资源。剖析窗口单列，按 `tools/analyze_gpu_profile.py` 核对时间线。
