#!/usr/bin/env bash
# Jetson, 2026-12-29 handoff. No device opens outside the private PTY pair.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
e="$HOME/edgevision-evidence/perception"
q="$e/J06"
work=$(mktemp -d "$q/home-check-XXXXXXXX")
printf 'Evidence %s\n' "$work"
bad=0
attempt() {
    local name=$1
    shift
    if "$@" >"$work/$name.log" 2>&1; then
        echo "PASS $name"
    else
        echo "FAIL $name"
        tail -6 "$work/$name.log"
        bad=1
    fi
}
sim() {
    local probe="$q/clockCompare-75vqCn/probe"
    echo "43c36d2ebce74170cb76effee23aa08172093b8a11a9163d9463dcfdc2592587  $probe" | sha256sum -c - || return 1
    python3 -B tools/j06_serial.py selftest --probe "$probe" --out "$work/pty"
}
attempt serial_tests python3 -B tests/test_j06_serial.py -v
attempt clock_tests python3 -B tests/test_j06_clock_report.py
attempt historical python3 -B tools/j06_clock_report.py "$q/J06-hw-20261227-R9zDLT/board02.jsonl" --out "$work/history.json"
attempt imu_tests python3 -B tests/test_j06_imu_report.py
attempt reopen_tests python3 -B tests/test_j06_reopen.py
attempt imu_history python3 -B tools/j06_imu_report.py "$q/J06-hw-20261227-R9zDLT/board02.jsonl" --known-bias 1 --out "$work/imu-history.json"
attempt simulation sim
if [[ -f "$work/pty/probe.jsonl" ]]; then
    attempt imu_pty python3 -B tools/j06_imu_report.py "$work/pty/probe.jsonl" --known-bias 1 --out "$work/imu-pty.json"
fi
attempt bottle_tests python3 -B tests/test_j04_bottle.py
attempt board_replay python3 -B tools/j04_bottle.py --root "$e/J04/J04-20261229-r1" --blind --out "$work/blind.json"
if [[ -f "$work/blind.json" ]]; then
    attempt digest python3 -B -c 'import json,sys; a,b=[json.load(open(p)) for p in sys.argv[1:]]; sys.exit(a!=b["jetson"]["replay"])' "$work/blind.json" evidence/2026-12-29/j04-bottle.json
fi
attempt continuity_tests python3 -B tests/test_j04_continuity.py
attempt continuity python3 -B tools/j04_continuity.py --root "$e/J04/J04-20261229-r1" --out "$work/continuity.json"
attempt clearance_tests python3 -B tests/test_j14_clearance_audit.py
attempt cached_delivery python3 -B tools/j14_run.py verify "$e/J14/J14-20261227-afqEB5/full"
exit "$bad"
