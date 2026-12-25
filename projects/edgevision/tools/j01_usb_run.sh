#!/usr/bin/env bash
# One J01 USB round: single owner, external timeout, tegrastats, exact binary hashes.
# usage: j01_usb_run.sh PROBE DEVICE MODEL.onnx LABELS NEW_OUT_DIR [SECONDS]
set -uo pipefail
if [ $# -lt 5 ]; then sed -n '2,3p' "$0"; exit 2; fi
probe=$1 device=$2 model=$3 labels=$4 out=$5 seconds=${6:-90}
[ -e "$out" ] && { echo "OUTPUT_EXISTS: $out" >&2; exit 2; }
if fuser "$device" >/dev/null 2>&1; then echo "CAMERA_BUSY: $device" >&2; exit 3; fi
mkdir -p "$out"
# Pin the patched upstream libraries; an ambient path can select the unpatched system copy.
export LD_LIBRARY_PATH=${J01_UPSTREAM_LIB:-/home/nvidia/jetson-inference-edgevision/build-baseline/aarch64/lib}
cmd=("$probe" --device "$device" --model "$model" --labels "$labels" --kind yolov8
     --preprocess cuda --seconds "$seconds" --out "$out/probe")
{
  date -Is
  printf '%q ' "${cmd[@]}"; echo
  sha256sum "$probe" "$model" "$labels" "$model".*.engine
  ldd "$probe" | grep -E 'jetson-(inference|utils)|tensorrt|nvinfer' | awk '{print $3}' | xargs sha256sum
  nvpmodel -q 2>/dev/null
  v4l2-ctl -d "$device" --get-fmt-video --get-parm --get-ctrl=auto_exposure,gain,white_balance_automatic,power_line_frequency
  echo "loadavg $(cat /proc/loadavg)"
  ps -eo pid,pcpu,rss,comm --sort=-pcpu | head -8
} > "$out/context.txt" 2>&1

tegrastats --interval 1000 > "$out/tegrastats.log" &
tpid=$!
# SIGTERM lets the probe stop capture cleanly; SIGKILL only if it hangs.
timeout -s TERM -k 30 $((seconds + 120)) "${cmd[@]}" > "$out/probe.log" 2>&1
code=$?
kill "$tpid" 2>/dev/null
wait "$tpid" 2>/dev/null
echo "$code" > "$out/exit_code"
fuser "$device" >/dev/null 2>&1 && echo "WARNING: camera still held" >> "$out/context.txt"
tail -n 1 "$out/probe.log"
exit "$code"
