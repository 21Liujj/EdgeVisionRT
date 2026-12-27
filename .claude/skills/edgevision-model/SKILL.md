---
name: edgevision-model
description: 模型来源、导出契约、精度对照、视觉剪枝与跨平台同源验证。
---

# 模型与准确率

以下路径相对 `projects/edgevision/`。按模型选择入口，量化细节查 `edgevision-quantization`。

- 锁定来源、许可、权重和导出哈希、实际构建参数、数据划分与标注版本。保留失败、阈值、对照版本。权重和引擎不入库。训练另记随机种子、配置与学习曲线。
- J01 先对 `models/yolov8n-coco.json` 和 `tools/yolo_reference.py`。M3 冻结契约使用 RGB 640 letterbox、114 填充、FP32 NCHW、输出 [1,84,8400]。根项目的旧 stretch 路径另计。
- 评测为多标签分数 >0.001、分类 NMS IoU 0.7，显示为单标签 >0.25。按实填边距逆映射，核对 COCO 类别 ID。逐张量误差与标注 AP 分报。
- `tools/j01_coco_full.py` 和 `tools/j01_coco_score.py` 复算 5000 图 FP16 bbox AP 37.33%，详见 `docs/j01-coco-full.md`。不得用 M3 的 200 图或量化留出集替代。
- J03 手检查 `tools/j03_detector_trt.py`、`tools/j03_eval.py`。手腕补框使该组召回 15.4% → 57.9%，另验 RTMDet 在 NMS 前截取 ONNX 子图并外置 NMS 后的框一致性。
- J04 查 `tools/j04_instances.py`、`tools/j04_optimize.py`。同 200 图框和掩膜 AP 保持 0.418/0.344，仍有 3 个实例分歧。遮挡恢复和身份切换另测。
- J10 查 `tools/j10_prune_visual.py` 和 `docs/j13-flow.md`。24 层视觉前馈宽度 4096 → 3584，同参数重建两组引擎，130 条中有效回答 105 → 55，保留原模型。语言权重未改。
- J08 跨平台按 `docs/aerial-cross-platform-ai.md` 核验同源 Pose 与改写图。J13 机器人结果按视频分组，单列拒答、覆盖率、共同作答误差及完成召回。
- 最小验证按改动运行 `python3 -B tests/test_j01_tools.py`、`python3 -B tests/test_j03_geometry.py`、`python3 -B tests/test_j04_instances.py` 或 `python3 -B tests/test_j10_prune_visual.py`，单测通过后再复跑相应标注集。
