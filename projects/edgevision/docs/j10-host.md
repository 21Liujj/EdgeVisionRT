# J10 / J11 · 视觉编码能否省下来？

[环境与核验](host-5070.md) · [匿名输入和评分协议](j11-host.md) · [公开实验记录](../evidence/2026-12-30/j10-host/) · [板端历史](j13-flow.md)

**结论**　保留完整权重。同一画面被多次询问时，复用视觉编码可以缩短离线批处理时间。缩窄前馈层的方案损失了大量可回答样本。改变提示词后识别出两次完成，也错报六次，维持人工复核。

## 同一份盲输入，三次独立加载

固定 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)。权重从 [Qwen 官方镜像](https://modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct)分段下载，合并后与固定版本的 Hugging Face LFS SHA-256 一致。使用 4,255,140,312 字节的 safetensors 文件。模型目录按固定版本还原，加载前核对权重、分词器与模板等九个运行配套文件。无远端自定义代码。

RTX 5070、Transformers 4.57.3、BF16、SDPA、单请求、贪心解码、最多 16 个新 token。每条输入一张 768 × 384 拼图、288 个视觉 token。每组额外预热第一条一次。仅接受终止的单个等级 1–5 或 UNKNOWN，格式不合规和截断独立统计。本轮三组均无非法输出。每组 130 条，来自 28 个源组，21 条真实完成，109 条未完成。

| 方案 | 有效作答 | 拒答 | 等级命中 | 完成命中 | 完成误报 | 请求 P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|
| [完整权重](../evidence/2026-12-30/j10-host/base-score.json) | 65 | 65 | 9 | 0 | 0 | 90.204 / 94.887 ms |
| [仅补充终态提示](../evidence/2026-12-30/j10-host/goal-score.json) | 59 | 71 | 12 | 2 | 6 | 90.077 / 92.938 ms |
| [仅剪视觉前馈层](../evidence/2026-12-30/j10-host/slim-score.json) | 10 | 120 | 2 | 0 | 0 | 87.867 / 90.560 ms |

- **模型改动**　复用 [原有通道排序](../tools/j10_prune_visual.py)，24 层各保留 3,968 / 4,096 个通道，按第一层权重行与偏置的联合 L2 范数乘第二层对应列范数排名，同时切片。视觉参数 406,957,056 → 400,662,528。新增 55 次拒答，未做恢复训练。还原时重新加载原版即可。
- **提示改动**　固定原版模型，要求检查目标和最终位置，明确夹爪仍在画面时也可能完成。与基线共同回答 58 条，纠正 6 条、改错 3 条。完成误报 6/109，无法直接用于自动确认。
- **时间边界**　单组各跑一次，记录读图校验、构造输入、生成和解析，不含模型加载和进程启动。测量记录在 [base](../evidence/2026-12-30/j10-host/base.json)、[goal](../evidence/2026-12-30/j10-host/goal.json)、[slim](../evidence/2026-12-30/j10-host/slim.json)。样本用于开发。旧板端拼图清单摘要不同，未做硬件间净收益归因。

## 复用图像特征

[实测六轮](../evidence/2026-12-30/j10-host/cache.json)采用同进程、单工作线程，三条预热请求，A/B、B/A、A/B 顺序。两种方案都按 JPEG 摘要分组，语言部分每条指令独立生成。B 在视觉塔输出处保留上一张图像的特征和 DeepStack 中间特征，检查图像张量、网格和精度完全相同后才复用。只缓存一个图像，进程退出释放。恢复输入顺序后六轮预测摘要与原版逐字节相同。

| 方法 | 每轮视觉编码 | 130 次请求耗时之和，三轮各自结果 | 中位数 |
|---|---:|---|---:|
| A · 独立编码 | 130 | 11.487、11.707、11.621 s | 11.621 s |
| B · 同图复用 | 77 | 10.115、10.170、10.290 s | 10.170 s |

合计耗时减少 **12.48%**，PyTorch 峰值已分配显存增加约 7.23 MiB。统计不含任务排队、排序和模型加载。原顺序只有两次相邻重复。分组适合预先拿到完整任务队列的离线评测。在线相机的帧内容持续变化，不应按相似图像或时间邻近直接复用。

## 复跑

在 projects/edgevision 下设置 MODEL 为本地模型目录，BUNDLE 为 J11 生成的 six-d28 目录，OUT 为新实验目录。仅评分端可访问参考表。

~~~bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for v in base goal slim; do
  python -B tools/j10_host.py --model "$MODEL" --blind "$BUNDLE/blind" --variant "$v" --out "$OUT/$v"
  control=()
  if [ "$v" != base ]; then control=(--control-run "$OUT/base"); fi
  python -B tools/j11_host.py score --bundle "$BUNDLE" --run "$OUT/$v" "${control[@]}" --out "$OUT/$v-score.json"
done
python -B tools/j10_host_cache.py --model "$MODEL" --blind "$BUNDLE/blind" --out "$OUT/bench"
~~~

[实际推理入口](../tools/j10_host.py) · [缓存入口](../tools/j10_host_cache.py) · [评分入口](../tools/j11_host.py)。原始图像、逐请求输入和模型均不入库。
