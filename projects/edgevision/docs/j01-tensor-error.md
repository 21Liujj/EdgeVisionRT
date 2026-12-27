# J01 · INT8 反量化后的逐张量误差

[离线工具](../tools/j01_tensor_error.py)只比较已导出的数组。需要 Python 和 NumPy。在 `projects/edgevision` 目录运行，输出路径须为新文件。

```bash
python -B tools/j01_tensor_error.py --reference ref.npz --candidate int8-dq.npz --out errors.json
python -B tests/test_j01_tensor_error.py -v
```

## 输入约定

一对 NPZ 对应一个样本。两边都用 `np.savez` 保存下列三个 Unicode 标量和各自的张量。示例中的变量由实际导出过程提供。

```python
binding = dict(__sample_id__=str(image_id), __input_sha256__=f32_sha256)
np.savez("ref.npz", **binding, __kind__="reference", **reference_tensors)
np.savez("int8-dq.npz", **binding, __kind__="dequantized", **dequantized_tensors)
```

`f32_sha256` 是 J01 预处理后送入模型的同一份连续 FP32 输入字节的 SHA-256，使用 64 位小写十六进制。
导出端必须分别核对输入。工具核验声明是否一致，并记录两份 NPZ 的哈希，无法仅凭输出数组证明输入或量化方式。
候选须使用实际尺度、零点和正确通道轴完成反量化。只接受有限、非空的 FP16、FP32 或 FP64 数组。
名称和原始形状必须逐项相同，布局、轴顺序、批次位置由导出端先对齐，程序不会广播或自动转置。

## 输出与边界

每个张量独立以 FP64 计算绝对误差的均值、线性插值 P99 和最大值，另给出展平向量的余弦相似度与
`SQNR = 20 log10(‖参考‖₂ / ‖候选 − 参考‖₂)`，单位 dB。未定义或非有限的比值用 JSON `null` 和原因表示。

- 参考全零时，两项比值均记 `ZERO_REFERENCE`，仍报告绝对误差。
- 参考非零、候选全零时，余弦记 `ZERO_CANDIDATE`，SQNR 为 0 dB。
- 非零参考完全匹配时，SQNR 的正无穷记为 `EXACT_MATCH`。

TensorRT 可能融合、重排或消除算子。另存原图张量名、engine 层名、精度和量化边界的映射，只比较语义相同的观测点。
真实饱和率需要量化点的整数码及有效码域，判定实际裁剪还需限幅前的数值或计数器。此工具不从反量化浮点值推断饱和率。
暴露中间输出可能改变融合和耗时。逐层 profiling 和端到端性能应在原始部署 engine 上另跑，并单独复核留出集业务指标。
单测仅使用合成数组，不代表真实 INT8 引擎结果。
