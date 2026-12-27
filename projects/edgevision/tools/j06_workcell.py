"""Cross-check C/Python RTU frames and exercise an advisory workcell gate.

No real actuator or bus access. Fixture composition is explicitly synthetic:
CAN, RTU and the visual demonstrations are independent test traces.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import j06_can as can
import j06_modbus as rtu

MAX_AGE_MS = 250
MAX_SKEW_MS = 100


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def assess(trial, now, heartbeat, sensor, vision):
    """Input envelope timestamps use one host monotonic timeline, in ms."""
    if not isinstance(trial, str) or not trial or type(now) is not int or now < 0:
        return 'HOLD', 'INVALID_CONTEXT'
    if isinstance(vision, dict) and vision.get('trial') == trial and vision.get('status') == 'CANCELLED':
        return 'CANCELLED', 'OPERATOR_CANCELLED'
    snapshots = (heartbeat, sensor, vision)
    if any(not isinstance(s, dict) for s in snapshots):
        return 'HOLD', 'MISSING_SIGNAL'
    if any(s.get('trial') != trial for s in snapshots):
        return 'HOLD', 'UNRELATED_TRIAL'
    times = [s.get('rx_ms') for s in snapshots]
    if any(type(t) is not int or t < 0 or not 0 <= now - t <= MAX_AGE_MS for t in times):
        return 'HOLD', 'STALE_OR_FUTURE'
    if max(times) - min(times) > MAX_SKEW_MS:
        return 'HOLD', 'MISALIGNED'
    if heartbeat.get('state') != 'READY' or heartbeat.get('node_ready') is not True:
        return 'HOLD', 'NODE_NOT_READY'
    generation = heartbeat.get('generation')
    if type(generation) is not int or not 0 <= generation <= 255 or any(
            type(s.get('generation')) is not int or s['generation'] != generation for s in snapshots):
        return 'HOLD', 'DEVICE_RESTARTED'
    if 'last_accepted' in heartbeat:
        raw = heartbeat['last_accepted']
        if (not isinstance(raw, dict) or type(raw.get('generation')) is not int
                or raw['generation'] != generation):
            return 'HOLD', 'DEVICE_RESTARTED'
        if (type(raw.get('status')) is not int or raw['status'] != can.READY
                or type(raw.get('fault')) is not int or raw['fault'] != 0):
            return 'HOLD', 'NODE_NOT_READY'
    if (sensor.get('valid') is not True or sensor.get('reason') != 'OK'
            or type(sensor.get('fault_code')) is not int or sensor['fault_code'] != 0
            or sensor.get('exception_code') is not None
            or type(sensor.get('presence')) is not int or sensor['presence'] not in (0, 1)
            or type(sensor.get('sample_counter')) is not int or not 0 <= sensor['sample_counter'] <= 65535):
        return 'HOLD', 'INVALID_SENSOR'
    if vision.get('status') == 'NOT_COMPLETED':
        return 'NOT_COMPLETED', 'VISUAL_FAILURE'
    if vision.get('status') != 'COMPLETED':
        return 'HOLD', 'VISUAL_UNCERTAIN'
    if sensor['presence'] == 0:
        return 'HOLD', 'OCCUPANCY_CONFLICT'
    return 'CONFIRMED', 'VISION_AND_OCCUPANCY'


def invoke(binary, *args):
    p = subprocess.run([str(binary.resolve()), *args], capture_output=True, text=True, timeout=3)
    require(p.returncode in (0, 1) and p.stdout.strip(), 'C decoder failed')
    return p.stdout.strip()


def crosscheck(rows, binary):
    """Compare only the wire layer. Ordering, timeout and faults are checked separately."""
    require(invoke(binary, 'request') == rtu.REQUEST.hex(), 'C request mismatch')
    reasons = {'WRONG_UNIT': 'BAD_ADDRESS', 'WRONG_FUNCTION': 'BAD_FUNCTION',
               'OLD_COUNTER': 'OK', 'DUPLICATE_COUNTER': 'OK', 'SENSOR_FAULT': 'OK'}
    checks, prev = [], None
    for i, row in enumerate(rows, 1):
        require(row['tx_id'] == i and row['request_hex'] == rtu.REQUEST.hex(), 'bad request or order')
        require(''.join(row['rx_chunks']) == row['response_hex'], 'read trace mismatch')
        data = bytes.fromhex(row['response_hex'])
        delayed = row['reason'] == 'TIMEOUT'
        result = rtu.validate(data, prev, delayed)
        require(all(row[k] == v for k, v in result.items()), f'Python decode mismatch {i}')
        if result['valid']:
            prev = result['sample_counter']
        if delayed:
            require(not data and row['late_hex'] and row['end_ns'] - row['start_ns'] >= rtu.TIMEOUT_MS*10**6,
                    'missing timeout evidence')
            data = bytes.fromhex(row['late_hex'])
            reference = rtu.validate(data)
            require(reference['valid'], 'invalid late fixture')
        else:
            require(not row['late_hex'], 'unexplained delayed data')
            reference = result
        decoded = json.loads(invoke(binary, 'decode', data.hex()))
        expected = reasons.get(reference['reason'], reference['reason'])
        require(decoded['status'] == expected, f'C decode mismatch {i}: expected {expected}')
        if expected == 'OK':
            payload = [int.from_bytes(data[k:k+2], 'big') for k in (3, 5, 7)]
            require([decoded[k] for k in ('presence','sample_counter','fault_code')] == payload,
                    'C register mismatch')
        elif expected == 'EXCEPTION':
            require(decoded['exception_code'] == reference['exception_code'], 'exception mismatch')
        checks.append(dict(tx=i, case=row['case'], wire=expected,
                           accepted=result['valid'], policy=result['reason'], delayed=delayed))
    require(checks and len(checks) == len(rtu.scenarios()), 'incomplete RTU fixture')
    return checks


def fixture_matrix(heartbeat, readings, tasks):
    """Re-time independent fixtures on a synthetic clock. No claim of physical simultaneity."""
    states = {x['state']: x for x in heartbeat}
    samples = {x['case']: x for x in readings}
    cases = [
        ('correct', 'READY', 'recovery', 'CONFIRMED'),
        ('correct', 'READY', 'before_wrap', 'HOLD'),
        ('wrong_object', 'READY', 'recovery', 'NOT_COMPLETED'),
        ('held', 'READY', 'recovery', 'HOLD'),
        ('occluded', 'READY', 'recovery', 'HOLD'),
        ('cancelled', 'OFFLINE', 'late', 'CANCELLED'),
        ('correct', 'OFFLINE', 'recovery', 'HOLD'),
        ('correct', 'STALE', 'recovery', 'HOLD'),
        ('correct', 'CONFIRMING', 'recovery', 'HOLD'),
        ('correct', 'READY', 'fault', 'HOLD'),
        ('correct', 'READY', 'duplicate', 'HOLD'),
        ('correct', 'READY', 'late', 'HOLD'),
        ('correct', 'READY', 'crc', 'HOLD')]
    result = []
    for idx, (task, state, case, expected) in enumerate(cases, 1):
        beat = states[state]
        link = dict(trial=f'demo-{idx}', generation=beat['last_accepted']['generation'])
        # rx_ms denotes last accepted heartbeat, not poll time.
        status, reason = assess(link['trial'], 2000,
                                {**beat, **link, 'rx_ms': 2000 - beat['heartbeat_age_ms']},
                                {**samples[case], **link, 'rx_ms': 1980},
                                {**tasks[task], **link, 'rx_ms': 1990})
        require(status == expected, f'fixture mismatch {idx}: {status}')
        result.append(dict(vision=task, can=state, rtu=case, expected=expected, status=status, reason=reason))
    return result


def run(can_log, rtu_log, task_summary, decoder, output):
    hashes = {}
    def load(path):
        data = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(data).hexdigest()
        return data
    beats = can.replay([json.loads(line) for line in load(can_log).splitlines()])
    require([x['state'] for x in beats['trace']] ==
            ['CONFIRMING','READY','STALE','OFFLINE','CONFIRMING','READY'], 'unexpected vcan sequence')
    readings = [json.loads(line) for line in load(rtu_log).splitlines()]
    tasks = json.loads(load(task_summary))
    checks = crosscheck(readings, decoder)
    matrix = fixture_matrix(beats['trace'], readings, tasks)
    report = dict(mode='COMPOSED_FIXTURES', physical_bus=False, synchronized_sources=False,
                  command_sent=False, decoder_sha256=hashlib.sha256(decoder.read_bytes()).hexdigest(),
                  sources=hashes, wire_checks=checks, scenarios=matrix,
                  checked=len(checks), passed=len(matrix), status='FIXTURES_PASS')
    with output.open('x') as fp:
        json.dump(report, fp, indent=2)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('can-log', 'rtu-log', 'task-summary', 'decoder', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    a = cli.parse_args()
    data = run(a.can_log, a.rtu_log, a.task_summary, a.decoder, a.out)
    print(json.dumps({k:data[k] for k in ('status','checked','passed','physical_bus')}))
