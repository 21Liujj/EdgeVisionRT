---
name: edgevision-task-eval
description: 评估 J11 机器人任务进度、完成召回、拒答和换指令/截短对照，区分 COCO 与任务指标。
---

# J11 任务级评测

在 `projects/edgevision/` 从 [业务基线](../../../projects/edgevision/docs/business-baselines.md) 选对照。人手撤离规则查 `edgevision-hand-object`。机械臂视频单独核对目标物、容器、末帧关系和释放证据。

- `tools/j13_ratings.py`、`tools/j13_compare.py` 做主机端评分与配对，`tools/j13_flow_score.py` 比含轨迹方案。模型仅看匿名输入。核实同一批任务、引擎和提示，不能混用旧部署与重建版本。
- 1–5 级精确命中分母用全部任务，UNKNOWN 计未命中。误差报告双方都作答的数量和 MAE，另列拒答、真完成召回、错报完成。按源轨迹整组重采样。先比固定 3、终帧和六帧，再加轨迹。
- [当前开发集](../../../projects/edgevision/docs/j13-droid28.md) 有 21 条参考 5 分、109 条其余等级。六帧完成召回 0/21。即使零误报也不能输出成功信号。COCO AP、相对检测器框一致率均不能替代机器人真值。
- 最小回归用 `python3 -B tests/test_j13_compare.py` 与 `python3 -B tests/test_j13_flow_score.py`。改进后查被纠正、改错和转拒答的行，在独立轨迹上复验。

[完成漏检审计](../../../projects/edgevision/docs/j11-completion-audit.md)用 `python3 -B tools/j11_completion_audit.py`。分别查同片换指令、同指令较短片和两类缺失，配对数与独立源组分列。

[J11 主机评分](../../../projects/edgevision/docs/j11-host.md)使用 tools/j11_host.py score --run，核查输入、预测、审计哈希及 EOS。对照用 --control-run，区分回答率、完成漏判和误报。运行 python3 -B tests/test_j11_host.py。
