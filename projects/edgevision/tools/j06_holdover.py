"""Opt-in lab test for FW 1.11. Keep the tty open while the host lease expires."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import os
import subprocess
import time

from j06_serial import require, sha

DIGEST = '46ac9c0ce9f57ab3573cea892eabe946017978cdd96d89155c1e8341cc5d9ffa'
ORDER = ('U1', 'V1', 'V2', 'U2', 'U3', 'V3', 'lease-A', 'lease-B')


def settings(name):
    require(name in ORDER, 'unknown trial')
    return dict(start=1000 if name == 'lease-A' else 200,
                steady=900 if name.startswith('V') else 1000,
                lease=int(name.startswith('lease-')),
                duration=15000 if name.startswith('lease-') else 30000)


def preflight(dev, probe):
    require(sha(probe) == DIGEST, 'probe mismatch')
    require(dev.parent == Path('/dev/serial/by-path') and dev.is_symlink()
            and dev.is_char_device() and os.access(dev, os.R_OK | os.W_OK), 'expected verified by-path tty')
    props = subprocess.check_output(['udevadm', 'info', '-q', 'property', '-n', dev],
                                    text=True, timeout=5)
    fields = dict(line.split('=', 1) for line in props.splitlines() if '=' in line)
    require(fields['ID_VENDOR_ID'] == '1a86' and fields['ID_MODEL_ID'] == '7523'
            and Path(fields['DEVNAME']) == dev.resolve(), 'not the selected CH340')
    require(len(subprocess.check_output(['lsusb', '-d', '1a86:7523'], timeout=5).splitlines()) == 1,
            'ambiguous converter')
    owner = subprocess.run(['fuser', dev], capture_output=True, timeout=5)
    require(owner.returncode == 1 and not owner.stderr.strip(), 'tty busy or ownership check failed')


def wait_probe(child, timeout):
    """Collect Linux per-process rusage and bound cleanup on interruption."""
    deadline = time.monotonic() + timeout
    try:
        while True:
            pid, status, usage = os.wait4(child.pid, os.WNOHANG)
            if pid:
                child.returncode = os.waitstatus_to_exitcode(status)
                return usage
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(child.args, timeout)
            time.sleep(0.01)
    finally:
        if child.returncode is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=2)


def capture(args, folder, cfg):
    child = None
    start = time.monotonic_ns()
    try:
        with (folder/'board.jsonl').open('xb') as log, (folder/'board.stderr').open('xb') as err:
            child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=err)
            usage = wait_probe(child, cfg['duration']/1000 + 5)
        result = dict(settings=cfg, probe_sha256=DIGEST, exit_code=child.returncode,
                      elapsed_ns=time.monotonic_ns()-start, user_s=usage.ru_utime,
                      system_s=usage.ru_stime, peak_kib=usage.ru_maxrss,
                      log_sha256=sha(folder/'board.jsonl'))
        with (folder/'run.json').open('x') as dst:
            json.dump(result, dst, allow_nan=False)
        require(child.returncode == 0, 'probe failed')
        with (folder/'board.jsonl').open() as stream:
            require(json.loads(stream.readline())['event'] == 'started', 'missing start')
            modem = json.loads(stream.readline())
            require(modem['event'] == 'modem_lines' and modem['set_code'] == modem['after_code']
                    == modem['after_bits'] == 0, 'modem policy')
    except BaseException as exc:
        # Keep partial logs local, including on Ctrl-C. Never proceed to the next run.
        failure = dict(settings=cfg, probe_sha256=DIGEST, error=type(exc).__name__,
                       exit_code=child.returncode if child is not None else None,
                       elapsed_ns=time.monotonic_ns()-start,
                       digests={f.name: sha(f) for f in (folder/'board.jsonl', folder/'board.stderr')
                                if f.is_file()})
        with (folder/'failure.json').open('x') as dst:
            json.dump(failure, dst, allow_nan=False)
        raise


def run(dev, probe, root):
    os.umask(0o077)
    root.mkdir()
    for name in ORDER:
        folder = root/name
        folder.mkdir()
        preflight(dev, probe)
        cfg = settings(name)
        args = [probe, '--device', dev, '--duration-ms', str(cfg['duration']),
                '--deassert-modem', '1', '--imu', '1', '--clock', '1', '--known-bias', '1',
                '--clock-start-ms', str(cfg['start']), '--clock-steady-ms', str(cfg['steady']),
                '--lease-test', str(cfg['lease'])]
        print(name, datetime.now().astimezone().isoformat(), flush=True)
        capture(args, folder, cfg)
        time.sleep(4)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--device', required=True, type=Path, help='verified lab CH340 by-path')
    cli.add_argument('--probe', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    opts = cli.parse_args()
    run(opts.device, opts.probe.resolve(strict=True), opts.out)
