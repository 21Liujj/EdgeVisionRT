# J10　现有 VLM 资产盘点（2026-12-25，只读；未加载模型）

donor `/home/nvidia/edgeqwen`（只读）。核对依据：`artifacts/2026-11-16/m7-vlm-assets-r3/manifest.json`、
`build/vlm-native-r1/manifest.json`。2026-12-25 复核：引擎、embedding、tokenizer/配置与构建输入的
大小和 SHA256 一致；bridge 二进制哈希一致。

## 可复用
| 资产 | 位置 | 说明 |
|---|---|---|
| 基础权重 | `models/Qwen3-VL-2B-Instruct/`（4.0 GB） | HF revision 89644892…，权重 SHA 7de1838c… |
| ONNX 导出 | `onnx/llm` 3.8 GB、`onnx/visual` 779 MB | 有 `checksums.sha256`（本次未复算） |
| LLM engine | `engines/llm/llm.engine` 3.45 GB，SHA 8150cfe5… | TensorRT-Edge-LLM 0.10.0；batch 1、输入 ≤2048、KV ≤4096 |
| 视觉 engine | `engines/visual/visual.engine` 824 MB，SHA ddf3abc3… | 每图 ≤512 token，总 ≤1024 |
| SDK | `TensorRT-Edge-LLM/build/…/libedgeqwen_runtime.a` 等 | `tools/build_vlm_bridge.py` 链接 |
| 适配层 | `apps/vlm_bridge.cpp`、`src/agent/vlm_process.cc` | 独立进程、JSONL、超时/取消、子进程回收 |
| M7 原始记录 | `artifacts/2026-11-16/m7-*` | resources、trace、失败现场 |
| 任务集 | `tests/agent_tasks_v1.json`（22 项） | 从未整批跑 |

## 缺口
- 引擎是 FP16。donor 报告里 INT8 只是计划；J10 的量化/剪裁对照还没有任何引擎。
- 缓存引擎与基础权重的导出谱系未重建：权重哈希一致不能证明 engine 由它导出。
- donor 的 README/阶段报告多处写 Qwen2-VL，与现有 `qwen3_vl` 引擎不是同一模型，其性能数字不继承。
- 内存：M7 R4 的 MemAvailable 最低约 158 MB。当前感知流水线进程 RSS 约 1.3 GB，与 VLM 常驻并行
  大概率放不下（推断，未实测），仍需沿用卸载/分时方案。
- 最后一次 M7 运行时冒烟（r4）断言失败（模型未按要求完成工具调用）；语义正确率、取消/超时/竞争、资源干扰未验收。
- J11 的语言定位需要框或点输出；现有链路只给工具编号和文字描述。

## 建议的下一步（需单独时间窗，独占 GPU）
1. 用 `j09_monitor.py` 包住 `tools/vlm_bridge_probe.py`，固定图复测首 token、生成速率、峰值内存，建立本阶段 E0。
2. 固定 22 任务与判分，再做量化或 token 裁剪的单变量对照。
