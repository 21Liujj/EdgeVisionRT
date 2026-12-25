#!/usr/bin/env bash
# Offline J01 replay on the Jetson from this run directory. Needs only the files here,
# system CUDA/TensorRT/python3-numpy-opencv and the build-baseline libraries (see README).
# Outputs go to a new directory under /tmp; nothing in the run directory is modified.
set -uo pipefail
R=$(dirname "$(dirname "$(readlink -f "$0")")")
cd "$R" || exit 1
# Use the frozen patched libraries shipped with the run, never an ambient /usr/local copy.
export LD_LIBRARY_PATH="$R/offline/lib"
sha256sum -c SHA256SUMS --quiet || { echo "SHA256SUMS FAILED"; exit 1; }
echo "1. SHA256SUMS OK ($(wc -l < SHA256SUMS) files)"
W=$(mktemp -d /tmp/j01-replay.XXXXXX)
fail=0
T="python3 -B offline/tools"

mkdir "$W/model" && cp inputs/model/yolov8n.onnx* "$W/model/"
if offline/bin/edgevision_yolo_tensor_probe "$W/model/yolov8n.onnx" inputs/m3fixed/corpus "$W/trt" > "$W/trt.log" 2>&1; then
  diffs=0; for f in jetson/fixed/trt-fp16/*.f32; do cmp -s "$f" "$W/trt/$(basename "$f")" || diffs=$((diffs+1)); done
  cmp -s jetson/fixed/trt-fp16/detections.jsonl "$W/trt/detections.jsonl" || diffs=$((diffs+1))
  echo "2. TensorRT re-run of 24 fixed inputs: differing files=$diffs"; [ $diffs -eq 0 ] || fail=1
else echo "2. TensorRT re-run FAILED, see $W/trt.log"; fail=1; fi

$T/j01_compare.py --package inputs/m3fixed --backend ort-cpu-jetson=jetson/ort-cpu/m3fixed/cpu \
  --backend trt-fp16=jetson/fixed/trt-fp16 --out "$W/cmp-m3fixed" | tail -n 1
[ "${PIPESTATUS[0]}" -eq 0 ] || fail=1
echo "3. M3 regression comparison in $W/cmp-m3fixed"

for run in jetson/usb/u-r1 jetson/usb/e-r*; do
  [ -d "$run/probe" ] || continue
  $T/j01_stats.py --run "$run/probe" --tegrastats "$run/tegrastats.log" --out "$W/stats-$(basename "$run").json" > /dev/null \
    || { echo "stats integrity FAILED: $run"; fail=1; }
  python3 -c 'import json,sys; s=json.load(open(sys.argv[1]))["steady"]; print("4.", sys.argv[2], "steady n=%s p50=%.3f p95=%.3f p99=%.3f ms fps=%.2f gap=%.1f ms" % (s["n"], s["p50_ms"], s["p95_ms"], s["p99_ms"], s["fps"], s["longest_gap_ms"]))' \
    "$W/stats-$(basename "$run").json" "$(basename "$run")"
done

if [ -f pc/pc-out.zip ]; then
  mkdir "$W/pc" && python3 -c 'import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' pc/pc-out.zip "$W/pc"
  (cd "$W/pc/reference" && sha256sum -c SHA256SUMS --quiet) || { echo "PC RESULT HASH FAILED"; exit 1; }
  grep -o '"cuda": "[^"]*"' "$W/pc/reference/summary.json"
  for g in j01 m3fixed; do
    args=(--backend "ort-cpu-pc=$W/pc/reference/$g/cpu")
    [ -d "$W/pc/reference/$g/cuda" ] && args+=(--backend "ort-cuda-pc=$W/pc/reference/$g/cuda")
    args+=(--backend "ort-cpu-jetson=jetson/ort-cpu/$g/cpu")
    [ $g = m3fixed ] && args+=(--backend trt-fp16=jetson/fixed/trt-fp16)
    if [ $g = j01 ]; then
      if [ -d jetson/fixed/j01-trt-fp16 ]; then args+=(--backend trt-fp16=jetson/fixed/j01-trt-fp16)
      else echo "j01 scene set: Jetson TensorRT output absent (BLOCKED, 16 inputs < probe minimum 20)"; fi
    fi
    echo "5. PC comparison $g:"; $T/j01_compare.py --package "inputs/$([ $g = j01 ] && echo set || echo m3fixed)" "${args[@]}" --out "$W/cmp-pc-$g" | tail -n 1
    [ "${PIPESTATUS[0]}" -eq 0 ] || fail=1
  done
else
  echo "5. PC results not present (pc/pc-out.zip): 5070 comparison pending"
fi
echo "REPLAY_$([ $fail -eq 0 ] && echo PASS || echo FAIL) outputs=$W"
exit $fail
