---
name: edgevision-core-control
description: 控制路由、任务幂等、帧所有权、取消超时和物理排空。
---

# 控制与所有权

以下路径相对 `projects/edgevision/`。先按问题选一条调用链。

- 帧池查 `include/edgevision/frame_lease.h`、`include/edgevision/frame_queue.h` 和 `src/frame/frame.cc`。采集者持有 WRITING，队列只收 READY，不得淘汰 INFLIGHT。epoch 防槽复用，generation 隔离会话。
- 任务查 `src/control_router.cc`、`src/task_manager.cc`。仅 poll 所有者改状态，后端调用在锁外，首帧与取消在同一锁内排序。分开核验受理、首帧 RUNNING 和最终交付。
- 请求绑定会话、帧与截止时间。恢复时递增 generation，保留原请求身份，拒收旧代完成。默认排队 1、执行 1、保留 256 条，历史满时不得静默驱逐幂等记录。
- `release_terminal` 仅清理可放弃重试的内部记录，也会删除幂等键。物理任务未结束时禁止释放。
- `src/inference/upstream_executor.cc` 的单个执行槽由工作线程持有。逻辑取消或过期只阻止结果发布，实际完成后再归还 lease、缓冲与上下文。
- 停止可抢占待执行请求。关闭时异步排空，以 `shutdown_complete` 为准。模型错误和相机错误分开，`src/health_monitor.cc` 换代清窗，未知值不得补零。
- J09 的 `src/j09_scheduler.cc` 只选逐帧动作，不管理执行槽。相关策略见 `edgevision-scheduling`。板端 Agent 保持暂停。
- 在已构建的主机测试目录执行 `ctest -R '^(frame_lease|frame_queue|task_manager|control_router|execution_router|health_monitor)$' --output-on-failure`。
- 主机测试只覆盖所有权和状态契约。真实 CUDA 在途取消、拔插和关停的历史验收见 `docs/m2-executor.md`，改动后按涉及路径复验。
