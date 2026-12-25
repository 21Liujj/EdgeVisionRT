# J01 主机复测：复用已有 Python 环境

`tools/j01_run_host.sh` 仍按原行为运行：每次新建 `.venv`，且**只要打包成功就返回 0**（即使测试或推理失败）。
本轮对它的两次修改被权限评审拒绝（见 journal EV-J01-004），因此这里给出逐步检查版的手工复测命令。
任一步失败即停止并返回非零；不生成“成功”ZIP。要求 CPU 与 CUDA 两组都实际执行。

在 5070 的 WSL 中，进入解开的主机包目录后整段执行（`REPO` 按实际路径改）：

```bash
bash -c '
set -euo pipefail
PY=/root/edgevision-j01-host.HusgpBDR/kit/.venv/bin/python
REPO=/mnt/d/EdgeVisionRT-Jetson/jetson-inference
test -x "$PY"
sha256sum -c SHA256SUMS --quiet
"$PY" -c "import cv2, numpy, onnxruntime as o; assert \"CUDAExecutionProvider\" in o.get_available_providers()"
out=pc-out-$(date +%Y%m%d-%H%M%S); mkdir "$out"
{ date -Is; uname -a; nvidia-smi; } > "$out/host-env.txt"
build=$(mktemp -d "$HOME/edgevision-j01.XXXXXXXX")
{ git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --short --branch
  cmake -S "$REPO/projects/edgevision" -B "$build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON -DEDGEVISION_ENABLE_V4L2=ON -DPython3_EXECUTABLE="$PY"
  cmake --build "$build" --parallel 2
  ctest --test-dir "$build" --output-on-failure; } > "$out/host-ctest.log" 2>&1
"$PY" -B tools/j01_host_reference.py --root . --group j01 --group m3fixed --out "$out/reference" > "$out/reference.log" 2>&1
"$PY" - "$out/reference/summary.json" <<EOF
import json, sys
g = json.load(open(sys.argv[1]))["groups"]
print({k: (v["cpu"], v["cuda"]) for k, v in g.items()})
expected = {"j01": 28, "m3fixed": 24}
assert set(g) == set(expected)
for name, n in expected.items():
    v = g[name]
    assert v["samples"] == n and v["cpu"] == v["cuda"] == "PASS", v
    assert v["kernel_events_by_provider"].get("CUDAExecutionProvider", 0) > 0, v
EOF
(cd "$out" && "$PY" -m zipfile -c ../pc-out.zip ./*)
"$PY" -m zipfile -t pc-out.zip
sha256sum pc-out.zip
echo J01_HOST_PASS
'; echo exit=$?
```

预期：末尾打印 `J01_HOST_PASS` 和 `exit=0`。只有这样才把 `pc-out.zip` 传回 Jetson 运行目录，再执行
`tools/j01_evening.py --run <目录> compare-pc <目录>/pc-out.zip`（它也会检查 CUDA 状态）。
已有环境缺包时不要在其中临时安装；改用原脚本新建环境，并以日志逐项核对结果。

主机环境缺少可选依赖时，CTest 可能将个别测试标为 Skipped，或未注册相应目标。记录实际通过、跳过和未注册项。板端 21/21 的结果单独引用。
