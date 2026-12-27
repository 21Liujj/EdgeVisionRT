---
name: edgevision-diagnostics
description: 查 Jetson 本地只读诊断、MCP 工具、文档检索和千问选证，区分运行服务与开发说明。
---

# Jetson 诊断助手

用户已暂停应用 Agent。保留 [既有记录](../../../projects/edgevision/docs/agent-products.md) 供说明与离线排错，接管项目不启动服务、不加载模型。`AGENTS.md` 是开发说明，与板上进程无关。

- 从 `projects/edgevision/agent/edgevision_agent/` 进入。`diagnostic.py` 管本机 Unix 套接字，`diag_policy.py` 检查资源和采样时效。节点存在只证明枚举成功。无流量证据时保留未知。
- `diag_mcp.py` 提供 get_status、get_experiment、search_docs。只读工具与根工程 `control_service/agent.py` 隔离。拒绝任意命令、控制采集、刷写或总线写入。
- `diag_search.py` 用本地文档查证。可选千问仅选候选证据序号，引用由程序组装。超时、内存不足、无证据时返回检索结果或未知。诊断进程不逐帧调度 YOLO。
- J09 的 `tools/j09_plan.py` 离线选策略，`tools/j09_review.py` 单请求异步复核。模型锁、会话与有效期独立检查，过期结果不参与决策。两者只做过实验。
- 在 `projects/edgevision/` 离线核对 `python3 -B tests/test_diag_policy.py` 和 `python3 -B tests/test_diag_mcp.py`。确认权限拒绝、过时采样和异常回退。
