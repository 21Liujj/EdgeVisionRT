---
name: edgevision-vlm-agent
description: J10 Qwen3-VL 模型优化、EdgeQwen 与 J11 语言定位。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J10 Qwen3-VL 模型优化、EdgeQwen 与 J11 语言定位

[阶段入口](../../../projects/edgevision/docs/aerial-vlm.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

依据[J09–J10 方案](../../../projects/edgevision/docs/aerial-vlm.md)复用历史引擎，核实权重谱系。至少验证一项模型级变体及回退，优先语言主干量化或敏感层精度恢复，单列系统调度收益与运行时支持。用同一批属性、空间指代、歧义和缺失目标请求对照模型命中、拒答、TTFT、内存与最长视觉空窗。

先验证历史串行基线，再比较按需请求。单列冷启动、双引擎、首 token、恢复和首次新检测。资源不足跳过，迟到答案不回写事件。

## V3.1 工程约束

先读 [M7](../../../projects/edgevision/docs/m7-agent.md) 的真实模型、工具与未完成项。
按需加载与本次任务有关的源码。

- 本地 VLM 独立验证后再接 Agent；固定模型版本、输入处理、内存预算和加载日志。
  规则匹配、固定回答或工具假结果不能充当模型驱动 Agent 验收。
- 运行时工具参数走明确 schema，所有控制走同一个 ControlRouter/TaskManager。
  不把自然语言拼入 shell，不绕过队列另开相机或直接改内部状态。
- 计划最多 6 步、任务排队初值 1，步骤和整体均有 deadline。只对可重试且幂等的
  工具有限重试；取消和过期不得发布迟到结果或释放未完成的 GPU 内存。
- 每步保留 tool_call_id、task_id、generation、frame_id、时间、终态、错误和摘要。
  回答引用实际工具数据，检测与 VLM 描述来源分别标记。
- 快照/报告有目录、数量、空间与保留预算，模型及图像不入 Git。
  用文档要求的真实任务集和调用轨迹验收，不能只验证 schema 格式。

开发 Agent 所用的仓库 SKILL 与产品 Agent 所调用的运行时工具分开维护；
新增工具的真实入口形成后再补该入口的调用说明，禁止用说明文件冒充已实现功能。

## 当前代码入口与验收边界

- 先看docs/m7-agent.md和evidence/2026-11-16-agent-checkpoint。原生构建/底层工具通过，
  完整Agent尚未验收；tests/agent_tasks_v1.json固定22任务，prompt-only探针不计其成绩。
- agent/edgevision_agent通过真实ROS Action走同一TaskManager；apps/vlm_bridge.cpp复用只读
  SDK，VlmProcess负责进程生命周期，AgentTools负责快照及模型协议。没有第二个相机入口。
- 模型输出格式、工具选择、目标完成、回答依据分别计分。registered-tool-id-v2中工具选择
  来自模型，参数由host注册schema构造；修改提示须记录revision并保留失败，不放松解析伪装通过。
- 8GB预算验证时先确认已释放全部实际GPU对象，再在唯一CUDA owner上释放本进程context；
  其他线程不得持有CUDA对象，绝不reset在途工作。资源计数和RSS/PSS/系统可用量不可混为总内存。
- prepare_vlm_assets默认保持原engine profile，仅在新目录组织所需资产；不改donor目录。
  缓存engine导出谱系与可选资产问题见journal EV-VLM-002/003，不能靠缩小JSON字段绕过profile验证。
