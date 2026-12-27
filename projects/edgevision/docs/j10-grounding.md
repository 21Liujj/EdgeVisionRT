# J10 · 单帧语义定位

给定一张快照、一组同帧候选和一句目标描述，`tools/j10_grounding.py` 调用一次本机 Qwen3-VL-2B-Instruct。它可以建议一个已有的 `track_id`，也可以返回 `UNKNOWN`。输出的 `task_decision` 始终为 `UNKNOWN`。[J11](aerial-task.md) 仍须独立核对连续身份、区域、手部撤离和任务终态。

## 输入

一份 JSON 文件只描述一张图。示例中的哈希与到期时间须用实际值替换。下方复跑脚本会生成它们。

```json
{
  "session": "offline",
  "generation": 1,
  "frame_id": 59,
  "image_sha256": "替换为原始图像文件的 SHA256",
  "expires_unix_ms": 0,
  "candidates": [{"track_id": 1, "box": [100, 60, 210, 270]}]
}
```

- 框使用原图像素 `[x1,y1,x2,y2]`。每个编号唯一，范围 1 至 999999999，最多 16 个候选。原图及编号图各限 4 MiB，JSON 限 32 KiB。框、掩膜和轨迹的来源映射保留在原始 J05 记录中。
- 默认使用 OpenCV 和 NumPy 在副本上标注编号框。已有同一组编号的 PNG/JPEG 可加 `--numbered`，此时宿主只需 Python 标准库，调用方须保证图上编号和清单相符。程序无法从像素独立证明轨迹来源。
- `--expect SESSION GENERATION FRAME_ID` 可校验上游独立提供的身份。省略时以清单为准。请求 ID 绑定清单、模型输入图、目标描述和随机数。进程退出后再核对源图、编号图、清单和请求内容。离线有效期限制本次查询的使用时间，不能证明历史帧仍代表当前现场。

## 在 Jetson 上复跑

从 `projects/edgevision` 执行。先确认已结束其他 GPU 工作，核对[引擎与插件](j10-asset-inventory.md)。将 `VIDEO` 和 `TRACKS` 设为同一次 J05 回放的原始视频与 `tracks.jsonl`，按真实记录设 `SESSION`、`GEN` 和 `FID`。示例采用第 59 帧。以下代码逐帧解码，与 `j05_pipeline.py` 的视频输入一样从 1 编号。

```bash
set -eu
: "${VIDEO:?需要原始视频}" "${TRACKS:?需要对应的 tracks.jsonl}"
SESSION=${SESSION:-offline}
GEN=${GEN:-1}
FID=${FID:-59}
old="$HOME/jetson-inference-edgevision/projects/edgevision"
assets="$old/artifacts/2026-11-16/m7-vlm-assets-r3"
base="$HOME/edgevision-evidence/perception/J10"
mkdir -p "$base"
run=$(mktemp -d "$base/J10-ground-XXXXXXXX")
echo "$run"
python3 -B tests/test_j10_grounding.py -v
if [ ! -f "$assets/llm/config.json" ] || [ ! -f "$assets/visual/visual.engine" ]; then
  assets="$run/assets"
  python3 -B tools/prepare_vlm_assets.py --donor "$HOME/edgeqwen" --profile original --out "$assets"
fi
python3 -B - "$VIDEO" "$TRACKS" "$SESSION" "$GEN" "$FID" "$run" <<'PY'
import cv2, hashlib, json, pathlib, sys, time
video, tracks, session, gen, fid, out = sys.argv[1:]
gen, fid, out = int(gen), int(fid), pathlib.Path(out)
with open(tracks, encoding='utf-8') as stream:
    row, = [r for r in map(json.loads, stream)
            if (r['session'], r['generation'], r['frame_id']) == (session, gen, fid)]
cap = cv2.VideoCapture(video)
for _ in range(fid):
    ok, frame = cap.read()
    if not ok:
        raise SystemExit('MISSING_VIDEO_FRAME')
cap.release()
image = out / 'frame.png'
if row['size'] != [frame.shape[1], frame.shape[0]] or not cv2.imwrite(str(image), frame):
    raise SystemExit('FRAME_SIZE_OR_WRITE_ERROR')
candidates = [dict(track_id=t['track_id'], box=t['box']) for t in row['tracks']
              if t['visible'] and t['confirmed'] and t['identity'] == 'known' and not t['conflicted']]
data = dict(session=session, generation=gen, frame_id=fid, candidates=candidates,
            image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
            expires_unix_ms=time.time_ns() // 1000000 + 300000)
(out / 'candidates.json').write_text(json.dumps(data), encoding='utf-8')
PY
python3 -B tools/j10_grounding.py \
  --binary "$old/build/vlm-native-r1/edgevision_vlm_bridge" \
  --llm "$assets/llm" --visual "$assets/visual" \
  --plugin "$HOME/edgeqwen/TensorRT-Edge-LLM/build/libNvInfer_edgellm_plugin.so" \
  --image "$run/frame.png" --manifest "$run/candidates.json" \
  --expect "$SESSION" "$GEN" "$FID" --query '蓝色瓶子' \
  --timeout-s 120 --out "$run/blue"
```

做缺失目标对照时，在有效期内用同一张图和同一份清单，将查询改成 `红色雨伞`，输出目录改为 `"$run/umbrella"`。每次都要求新的输出目录。按已登记的板端内存预算，可传 `--min-available-mib N`，加载前检查系统 MemAvailable。默认未设置此门槛，预算检查只覆盖启动时刻。冷启动峰值与干扰需另用 `tools/j09_monitor.py` 采样。

## 核验和边界

检查 `result.json` 中的 `selection`、`reason`、`response.text` 和 `response.finish_reason`，再对照 `manifest.json`、编号图、`request.jsonl` 和 `bridge.log`。退出码 0 表示得到了格式合法的候选或明确拒答。退出码 2 表示输入、资源、时限或桥协议校验未通过。拒绝情况下保留可读到的原始回答，选择结果为 `UNKNOWN`。

初次板端第 59 帧查询蓝瓶返回 `[1]`，查询红伞返回 `UNKNOWN`。两次均按 `end-of-sequence` 结束。首版未识别该正常结束码，原失败记录应保留。提示词仍为 `numbered-box-v1`。解析器 `strict-id-or-singleton-v2` 接受完整的十进制编号或只含一个整数的 JSON 数组，仍须命中本帧清单。字符串数组、布尔、浮点、多个 ID、额外解释、截断或错请求均拒绝。这两个样例只能作为接口回归。

时间来自同机单调钟。启动至请求包含加载与预热，桥内请求时间覆盖该次生成调用及相关处理，结束至回收包含输出和进程退出。三者无法分解出首 token 时延。超时后回收子进程可令总耗时超出请求期限，迟到答案无效。离线夹具只验证协议和降级。量化收益、语义准确率、实时共驻和任务完成率见 [J09–J10 验收](aerial-vlm.md)。
