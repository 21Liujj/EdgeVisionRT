---
name: edgevision-robot-flow
description: 串联同一批机器人视频的全帧检测、片内跟踪、轨迹提示及 MCAP 读回，排查输入错配。
---

# J13 视频到任务证据

在 `projects/edgevision/` 按断点查 [链路实测](../../../projects/edgevision/docs/j13-flow.md)，无需接相机或启动诊断服务。

1. `tools/j13_flow.py` 校验匿名映射和视频摘要，解码到 EOF。当前文件为 320×192、10 Hz，末帧时间间隔以核验记录为准。相同视频只检测一遍，每段重置跟踪器。
2. 复用 `tools/yolo_reference.py` 的 RGB、640 letterbox、分类 NMS 和原图坐标。空帧也计数。连续帧的同类 IoU 关联仅表示片内身份，光流传播不能补检测置信度。
3. `tools/j13_hints.py` 按任务、视频与拼图摘要绑定轨迹。`tools/j13_resident.py` 接受匿名输入和可选轨迹。固定六帧、指令、引擎，单独改变提示。无稳定轨迹也保留样本。
4. `tools/j13_flow_bag.py` 逐条验证末帧引用、话题计数和载荷。跨片时钟为合成时间。原回放 11,865 感知 + 130 任务，共 11,995 条。不能由此认定有实时执行。

先跑 `python3 -B tests/test_j13_flow.py` 和 `python3 -B tests/test_j13_hints.py`。复算旧结果用 `python3 -B evidence/2026-12-27/flow/verify.py`。
