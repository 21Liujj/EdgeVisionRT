---
name: edgevision-quantization
description: 诊断 J01/J08 INT8 PTQ、QDQ、逐张量误差、TensorRT 融合层耗时及精度回退。
---

# 量化与算子定位

从 `projects/edgevision/` 进入。[COCO 全量](../../../projects/edgevision/docs/j01-coco-full.md) 的 5,000 图 FP16 AP 为 37.333%，复现到公开精度。和下方 168 图子集分开报告。

- `tools/j01_ptq.py` 锁定校准与评测清单，`tools/j01_ptq_eval.py` 依次比较原 FP32、换 opset、QDQ、TensorRT FP16 和混合精度。新全量评测从独立训练划分校准，保持权重、letterbox、阈值和后处理一致。
- `tools/j01_ptq_tensors.py` 导出张量，`tools/j01_tensor_error.py` 比同名、同形状和已反量化的输出。先查最早误差，再查后续放大。单张异常只用于定位。
- `tools/j01_engine_profile.py` 按独立轮次统计时延和层表，分开计时与 profiling。融合层和 ONNX 算子无法简单一一对应。候选重排成本高，先做单层或层组精度回退，再测小目标 AP、漏检、时延和能量。
- [PTQ 实测](../../../projects/edgevision/docs/j01-ptq.md) 中 AP 38.66 → 36.07，GPU 计算 P50 增加 2.50%。保留 FP16。Pose 和 QAT 另验，不能沿用检测器成绩。
- 最小验证用 `python3 -B tests/test_j01_tensor_error.py` 和 `python3 -B tests/test_j01_engine_profile.py`。

[DFL 单层回退与原图重建](../../../projects/edgevision/docs/j01-dfl.md)先跑 `python3 -B tools/j01_dfl_report.py` 和 `python3 -B tests/test_j01_dfl_report.py`。按控制图、历史引擎、本轮重建分组。比较分类张量、固定阈值命中与 COCO AP，分别量 trtexec、DROID 同步调用与板输入能耗。重做使用 `tools/j01_dfl_bench.sh`，实验输出必须另建目录。
