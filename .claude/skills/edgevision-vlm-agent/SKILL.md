---
name: edgevision-vlm-agent
description: J10 本地 Qwen3-VL、EdgeQwen 桥接、视觉剪枝与历史 M7 模型证据。
---

# J10 本地视觉语言模型

以下路径和命令相对 `projects/edgevision/`。应用层 Agent 已暂停。诊断助手另见 `edgevision-diagnostics`。

- 单帧候选查询查 `tools/j10_grounding.py`，最小校验用 `python3 -B tests/test_j10_grounding.py`。CPU 夹具只验协议。模型仅可选当前候选 ID 或 UNKNOWN，任务完成另由 J11 判定。
- `apps/vlm_bridge.cpp` 复用只读 EdgeQwen SDK。核对 READY、请求 ID、快照哈希、会话、代次和有效期。拒绝越界及迟到结果，不放宽解析掩盖失败。
- 资产查 `docs/j10-asset-inventory.md`。核实权重来源、处理器、插件、引擎及 profile。新目录构建，保留原件，配置变化须核对引擎实际支持。
- `tools/j10_prune_visual.py` 对 24 个视觉前馈块剪枝，配对结果见 `docs/j13-flow.md`。重建原版与剪枝版有效回答 105→55（共 130 条），保留原版 FP16。此实验未验证语言量化。
- 同输入比较命中、错认、拒答、首 token、峰值、恢复和实时空窗，单列冷启动与整次请求。模型变化、提示和调度分别消融，保留回退。资源紧张时跳过，GPU 完成前不回收。
- 历史 M7 只按需查 `docs/m7-agent.md`、`src/agent/vlm_process.cc` 或 `src/agent/agent_tools.cc`。桥接探针不计入 `tests/agent_tasks_v1.json` 的 22 项验收。
- 旧工具链保持注册 schema 和唯一 ControlRouter。计划最多 6 步，排队初值 1，逐步与全程限时，仅幂等且可重试请求有限重试。模型文本不直接进入 shell 或控制路径，快照和权重不入 Git。

纯端侧为 P0，默认关闭[端边协同 P1](../../../projects/edgevision/docs/aerial-vlm.md#edge-option)。固定同源模型、输入与解码契约，仅切换语义执行位置。单列命中、错认、拒答与 TTFT。继续保留本地模型级优化与回退。方案尚未上线，离线双端对照单独报告。

[J10 主机实验](../../../projects/edgevision/docs/j10-host.md)用 tools/j10_host.py 比较完整权重、终态提示与剪枝。tools/j10_host_cache.py 仅用于固定模型和按图分组的离线请求。测试入口 python3 -B tests/test_j10_host.py。主机复现查 [GPU 环境](../../../projects/edgevision/docs/host-5070.md)。
