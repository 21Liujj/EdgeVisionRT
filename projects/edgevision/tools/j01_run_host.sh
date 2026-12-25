#!/usr/bin/env bash
# J01 host side (RTX 5070, WSL Ubuntu). Run from the unpacked kit directory:
#   bash run_host.sh [/mnt/d/EdgeVisionRT-Jetson/jetson-inference]
# With the repository path it also records the project's host CTest.
# Produces pc-out.zip; copy it back to the Jetson run directory under pc/.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
sha256sum -c SHA256SUMS --quiet || { echo "PACKAGE_HASH_MISMATCH"; exit 1; }
out=pc-out-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
{
  date -Is; uname -a; nvidia-smi
} > "$out/host-env.txt" 2>&1

if [ $# -ge 1 ]; then
  src=$1/projects/edgevision
  build=$(mktemp -d "$HOME/edgevision-j01.XXXXXXXX")
  {
    git -C "$1" rev-parse HEAD; git -C "$1" status --short --branch
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON -DEDGEVISION_ENABLE_V4L2=ON &&
    cmake --build "$build" --parallel 2 && ctest --test-dir "$build" --output-on-failure
    echo "host_ctest_exit=$?"
  } > "$out/host-ctest.log" 2>&1
  tail -n 3 "$out/host-ctest.log"
else
  echo "host CTest not run: no repository path given" | tee "$out/host-ctest.log"
fi

python3 -m venv .venv || { echo "need: sudo apt install python3-venv"; exit 1; }
.venv/bin/pip install -q -r requirements-host.txt 2>&1 | tee "$out/pip.log"
.venv/bin/pip freeze > "$out/pip-freeze.txt"
.venv/bin/python -B tools/j01_host_reference.py --root . --group j01 --group m3fixed --out "$out/reference" 2>&1 | tee "$out/reference.log"
echo "reference_exit=${PIPESTATUS[0]}" >> "$out/reference.log"
python3 - "$out" <<'EOF'
import pathlib, sys, zipfile
out = pathlib.Path(sys.argv[1])
with zipfile.ZipFile('pc-out.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.suffix != '.zip':
            z.write(p, p.relative_to(out).as_posix())
EOF
sha256sum pc-out.zip
