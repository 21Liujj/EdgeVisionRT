#!/usr/bin/env bash
# Run only on a free Jetson. All outputs, including failed builds, stay outside the inputs.
set -euo pipefail
umask 077
if (( $# != 7 )); then
    echo "usage: bash j01_dfl_bench.sh QB CORPUS TRUTH PINNED18380 FP16 DROID77 NEW" >&2
    exit 2
fi
tools=$(cd "$(dirname "$0")" && pwd)
x=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
test -x "$x"
qb=$(realpath -e "$1")
corpus=$(realpath -e "$2")
truth=$(realpath -e "$3")
pin=$(realpath -e "$4")
fp16=$(realpath -e "$5")
frames=$(realpath -e "$6")
mkdir -- "$7"
cd "$7"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c - <<EOF
4857636173fda1c789c9406d9e67ab1960e795c44d5164ddf12f2c799ba211c5  $qb/mixed.engine
2925e839f38ff81f186db6284e6e369c23399fdd50914b10526fd8a8c0474519  $fp16
a24f7f3ed4843244b9645fdfb6417ae98682ec434cff0219b7e9b37f2f5a345d  $pin
d1e09607694723ee207885704346ab47f49333acda715d9d454d8d6a4acb469e  $truth
EOF

build_variant() {
    "$x" --onnx="$1" --int8 --fp16 --saveEngine="$2.engine" --skipInference \
        --profilingVerbosity=detailed --memPoolSize=workspace:1024 >"$2-build.log" 2>&1
    sha256sum "$2.engine"
}
score_variant() {
    python3 -B "$tools/j01_ptq_eval.py" --model "$1" --corpus "$corpus" --truth "$truth" \
        --out "$2" >"$2-eval.log" 2>&1
}
profile_variant() {
    local dst="$1-time" serial=$3
    "$x" --loadEngine="$2" --loadInputs="images:$pin" --warmUp=1000 --duration=3 \
        --iterations=100 --infStreams=1 --separateProfileRun \
        --exportProfile="$dst/profile-$serial.json" --exportTimes="$dst/times-$serial.json" \
        --exportLayerInfo="$dst/layers-$serial.json" >"$dst/run-$serial.log" 2>&1
}
profile_pair() {
    mkdir "$1-time" "$2-time"
    for step in A1 B1 B2 A2 A3 B3; do
        case "$step" in
            A*) profile_variant "$1" "$3" "${step:1}" ;;
            B*) profile_variant "$2" dfl.engine "${step:1}" ;;
        esac
    done
    for tag in "$1" "$2"; do
        python3 -B "$tools/j01_engine_profile.py" "$tag-time" "$tag-profile"
    done
}
python3 -B "$tools/j01_ptq_restore.py" --ptq "$qb" --out restore
build_variant restore/dfl-float.onnx dfl
score_variant dfl.engine dfl
python3 -B "$tools/j01_ptq_pairs.py" --root "$qb" --candidate dfl --out pairs.json
profile_pair mixed dfl "$qb/mixed.engine"
score_variant restore/dfl-float.onnx ort
python3 -B "$tools/j01_dfl_replay.py" --frames "$frames" --mixed "$qb/mixed.engine" \
    --dfl dfl.engine --old "$qb/robot-peaks.json" --out droid.json
profile_pair fp16 retest "$fp16"
python3 -B "$tools/j01_dfl_control.py" --qb "$qb" --work "$PWD" --corpus "$corpus" --out control.json
build_variant "$qb/conv-qdq.onnx" rebuilt
score_variant rebuilt.engine rebuilt
python3 -B "$tools/j01_ptq_pairs.py" --root "$qb" --candidate rebuilt --out rebuilt-pairs.json
python3 -B "$tools/j01_dfl_control.py" --qb "$qb" --work "$PWD" --corpus "$corpus" \
    --rebuilt --out rebuilt-control.json

profile_pair rebuilt ablate "$PWD/rebuilt.engine"
python3 -B "$tools/j01_robot_agreement.py" --frames "$frames" --reference "$PWD/rebuilt.engine" \
    --candidate "$PWD/dfl.engine" --out same-build-droid.json
