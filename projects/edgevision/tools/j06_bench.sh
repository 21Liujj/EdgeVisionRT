#!/usr/bin/env bash
# Linux fixtures only. No hardware, serial device argument, or privileged fallback.
set -euo pipefail
umask 077

usage() {
    printf 'Usage: bash %s --out NEW_DIRECTORY\n' "$0"
}

if [[ $# == 1 && $1 == --help ]]; then
    usage
    exit 0
elif [[ $# == 2 && $1 == --out ]]; then
    out=$2
elif [[ $# == 1 && $1 != -* ]]; then
    out=$1
else
    usage >&2
    exit 2
fi
if [[ -z $out || $out == -* ]]; then
    usage >&2
    exit 2
fi
[[ $out == /* ]] || out="$PWD/$out"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $(uname -s) != Linux ]]; then
    echo 'Linux with user/network namespaces, vcan and PTYs is required.' >&2
    exit 1
fi
export PATH="$PATH:/usr/sbin:/sbin"
for cmd in gcc python3 unshare ip sh tee; do
    command -v "$cmd" >/dev/null || { echo "Missing dependency: $cmd" >&2; exit 1; }
done

# Only the parent may already exist. Keep partial evidence if a step fails.
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out" || { echo "Expected a new output directory: $out" >&2; exit 1; }
trap 'printf "Failed at %s. Evidence in %s\n" "$stage" "$out" >&2' ERR

stage=modbus-c
src=firmware/workcell
gcc -std=c99 -Wall -Wextra -Werror "$src/modbus_input.c" "$src/cli.c" -o "$out/cli"
gcc -std=c99 -Wall -Wextra -Werror "$src/modbus_input.c" "$src/test_modbus_input.c" -o "$out/test_modbus_input"
"$out/test_modbus_input" | tee "$out/c-test.log"

stage=can-c
gcc -std=c99 -Wall -Wextra -Werror "$src/can_heartbeat.c" "$src/test_can_heartbeat.c" -o "$out/test_can_heartbeat"
"$out/test_can_heartbeat" | tee "$out/c-can-test.log"
"$out/test_can_heartbeat" --vectors > "$out/can-vectors.jsonl"
python3 -B - "$out/can-vectors.jsonl" <<'PY' | tee "$out/can-agreement.log"
import json
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
import j06_can as can
rows = [json.loads(line) for line in Path(sys.argv[1]).read_bytes().splitlines()]
if len(rows) != 8:
    raise ValueError('incomplete CAN vectors')
keys = ('seq', 'generation', 'status', 'fault', 'tick_ms')
for i, row in enumerate(rows, 1):
    beat = can.Heartbeat(*(row[k] for k in keys))
    if (row['can_id'] != can.CAN_ID or row['dlc'] != can.WIRE.size
            or beat.encode().hex() != row['data'] or can.Heartbeat.decode(bytes.fromhex(row['data'])) != beat):
        raise ValueError(f'C/Python CAN mismatch at vector {i}')
trace = can.replay([{k: row[k] for k in ('at_ms','can_id','dlc','data')} for row in rows])
states = [x['state'] for x in trace['trace']]
if states != 'STARTING CONFIRMING READY READY FAULT STARTING CONFIRMING READY'.split():
    raise ValueError('unexpected CAN state transition')
print(f'CAN C/Python agreement: {len(rows)} vectors, {" ".join(states)}')
PY

stage=vcan
unshare -Urn sh -ec '
    ip link add dev vcan0 type vcan
    ip link set dev vcan0 up
    exec python3 -B tools/j06_socketcan.py selftest --out "$1"
' sh "$out/vcan"

stage=modbus-pty
python3 -B tools/j06_modbus.py selftest --out "$out/rtu"

stage=j11-demo
python3 -B tools/j11_replay.py --demo --out "$out/j11"

stage=workcell
python3 -B tools/j06_workcell.py --can-log "$out/vcan/events.jsonl" \
    --rtu-log "$out/rtu/events.jsonl" --task-summary "$out/j11/summary.json" \
    --decoder "$out/cli" --out "$out/workcell.json"
printf 'Synthetic workcell report: %s/workcell.json\n' "$out"
