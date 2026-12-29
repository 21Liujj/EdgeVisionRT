---
name: edgevision-delivery
description: J07 独立 SDK 消费、J14 系统交付、分级长稳和故障恢复验收。
---

# J07 与 J14 交付

以下路径和命令相对 `projects/edgevision/`。

- SDK 见 `docs/j07-sdk.md`。启用 `EDGEVISION_INSTALL_PERCEPTION_SDK` 后，从安装目录单独构建 `examples/perception_consumer/`，核对正常帧、回退、缺字段和空输入。
- 离线检查用 `python3 -B tests/test_j14_run.py`。已有回放目录用 `python3 -B tools/j14_run.py verify "$RUN"`，仅按需查 `docs/j14-replay.md`。
- `tools/j14_soak.py` 的 80 轮、38,400 帧是 CPU 缓存一致性证据。实时相机、持续 GPU、功耗和掉线恢复另验。
- 按 `docs/aerial-metrics.md` 的 J14 节冻结 P0 配置、模型、标定、SDK、节奏和预算。30 分钟、2 小时、12 小时分别记录 run_id、起止、退出原因、温度、功耗、内存、最长空窗及原始日志。未结束不计通过。
- 故障另轮注入，量解除至首个新鲜合法结果，核查陈旧提交、重复提交和未恢复数。交付独立复算、环境锁、部署与回退步骤。
- 部署核对端口、配置和唯一相机所有者，保留旧服务与用户修改。Web 走 ControlRouter，断开浏览器不停止采集。预览、编码和写盘限频且有界。
- `site/dist/` 只展示已验证的静态证据，核对页面与台账。实时控制台、RTSP 与硬件编码逐项实测，不能从参数推断 NVENC 能力。

核对[第 269 帧后的撤手证据](../../../projects/edgevision/docs/j14-clearance-audit.md)，运行 `python3 -B tests/test_j14_clearance_audit.py` 和 `python3 -B tools/j14_clearance_audit.py --run "$RUN" --out "$NEW"`。加 `--mcap` 需安装 Python MCAP 与 ROS 2 解码依赖。分开检查同手、所有可见手、无观测和取消。

[单路相机 30 分钟预检](../../../projects/edgevision/docs/j01-preflight.md)已结束，有墙钟遥测缺口。J14 冻结全栈与物理恢复另验。
