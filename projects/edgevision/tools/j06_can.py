"""Offline bench proposal: simulated F407 heartbeat 0x181. No CAN interface I/O."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import struct


CAN_ID = 0x181
WIRE = struct.Struct('<BBBBI')
STARTING, READY, FAULT = 0, 1, 2
STALE_MS, OFFLINE_MS = 300, 1000
FLAGS = ('extended', 'rtr', 'fd', 'error')


@dataclass(frozen=True)
class Heartbeat:
    seq: int
    generation: int
    status: int
    fault: int
    tick_ms: int

    def __post_init__(self):
        fields = (self.seq, self.generation, self.status, self.fault, self.tick_ms)
        if any(type(x) is not int or not 0 <= x <= limit
               for x, limit in zip(fields, (255, 255, 255, 255, 0xffffffff))):
            raise ValueError('field range')
        if self.status not in (STARTING, READY, FAULT) or (self.status == FAULT) != bool(self.fault):
            raise ValueError('inconsistent status/fault')

    def encode(self):
        return WIRE.pack(self.seq, self.generation, self.status, self.fault, self.tick_ms)

    @classmethod
    def decode(cls, data):
        if len(data) != WIRE.size:
            raise ValueError('DLC must be 8')
        return cls(*WIRE.unpack(data))


class Monitor:
    """One synthetic timeline. Host times measure freshness, MCU ticks verify progress."""
    def __init__(self):
        self.now = self.bus_ms = self.rx_ms = self.last = None
        self.ready = False
        self.counts = Counter()

    def _frame(self, event):
        can_id, data = event.get('can_id'), event.get('data')
        if any(event.get(flag, False) is not False for flag in FLAGS):
            return 'unsupported'
        if (type(can_id) is not int or not 0 <= can_id <= 0x7ff or
                not isinstance(data, str) or not re.fullmatch(r'(?:[a-fA-F0-9]{2}){0,8}', data)):
            return 'malformed'
        size = len(data) // 2
        dlc = event.get('dlc', size)
        if type(dlc) is not int or dlc != size:
            return 'malformed'
        self.bus_ms = self.now  # Includes other standard data frames and duplicates.
        if can_id != CAN_ID:
            return 'other_id'
        if size != WIRE.size:
            return 'wrong_length'
        try:
            beat = Heartbeat.decode(bytes.fromhex(data))
        except ValueError:
            return 'bad_status'

        prev = self.last
        confirmed = False
        if prev is not None:
            generation_step = (beat.generation - prev.generation) & 0xff
            if generation_step >= 128:
                return 'old_generation'
            if generation_step:
                self.counts['generation_changes'] += 1
            else:
                step = (beat.seq - prev.seq) & 0xff
                if not step:
                    return 'duplicate' if beat == prev else 'sequence_conflict'
                if step >= 128:
                    return 'out_of_order'
                tick_step = (beat.tick_ms - prev.tick_ms) & 0xffffffff
                if not 0 < tick_step < 0x80000000:
                    return 'tick_not_forward'
                self.counts['sequence_holes'] += step - 1
                confirmed = (step == 1 and prev.status == READY and
                             0 < self.now - self.rx_ms < STALE_MS)
        self.ready = beat.status == READY and confirmed
        self.last, self.rx_ms = beat, self.now
        return 'accepted'

    def step(self, event):
        if not isinstance(event, dict) or event.keys() - {'at_ms', 'can_id', 'data', 'dlc', *FLAGS}:
            raise ValueError('unknown event shape')
        now = event.get('at_ms')
        if type(now) is not int or now < 0 or (self.now is not None and now < self.now):
            raise ValueError('at_ms must be nondecreasing nonnegative integers')
        if self.rx_ms is not None:
            for threshold, key in ((STALE_MS, 'stale_entries'), (OFFLINE_MS, 'offline_entries')):
                # Count intervals even if no polls occurred while the link was silent.
                if self.now < self.rx_ms + threshold <= now:
                    self.counts[key] += 1
        self.now = now
        result = 'poll' if len(event) == 1 else self._frame(event)
        self.counts[result] += 1
        age = None if self.last is None else now - self.rx_ms
        if age is None:
            state = 'UNSEEN'
        elif age >= OFFLINE_MS:
            state = 'OFFLINE'
        elif age >= STALE_MS:
            state = 'STALE'
        elif self.last.status == FAULT:
            state = 'FAULT'
        elif self.last.status == STARTING:
            state = 'STARTING'
        else:
            state = 'READY' if self.ready else 'CONFIRMING'
        return dict(at_ms=now, result=result, state=state, node_ready=state == 'READY',
                    bus_active=self.bus_ms is not None and now - self.bus_ms < STALE_MS,
                    heartbeat_age_ms=age, last_accepted=asdict(self.last) if self.last else None)


def replay(events):
    monitor = Monitor()
    trace = [monitor.step(row) for row in events]
    if not trace:
        raise ValueError('empty replay')
    return dict(protocol='isolated_bench_0x181_v1', physical_can_tested=False,
                vision='NOT_OBSERVED', stale_ms=STALE_MS, offline_ms=OFFLINE_MS,
                event_count=len(trace), frame_count=len(trace) - monitor.counts['poll'],
                counts=dict(monitor.counts), final=trace[-1], trace=trace)


def fixture():
    def beat(at, seq, gen, tick, status=READY, fault=0):
        payload = Heartbeat(seq, gen, status, fault, tick)
        return dict(at_ms=at, can_id=CAN_ID, data=payload.encode().hex())

    return [
        beat(0, 254, 7, 2**32 - 200), beat(100, 255, 7, 2**32 - 100),
        beat(200, 0, 7, 0), beat(220, 0, 7, 0), beat(250, 255, 7, 2**32 - 100),
        beat(300, 1, 7, 0), dict(at_ms=500), dict(at_ms=1190, can_id=123, data='ff'),
        dict(at_ms=1200), beat(1300, 11, 7, 1100), beat(1400, 12, 7, 1200),
        beat(1500, 0, 8, 0, STARTING), beat(1550, 13, 7, 1300),
        beat(1600, 1, 8, 100), beat(1700, 2, 8, 200), beat(1800, 3, 8, 300, FAULT, 42),
        beat(1900, 4, 8, 400), beat(2000, 5, 8, 500),
    ]


def selftest(report):
    expected = dict(accepted=11, poll=2, duplicate=1, out_of_order=1, tick_not_forward=1,
                    other_id=1, old_generation=1, generation_changes=1, sequence_holes=10,
                    stale_entries=1, offline_entries=1)
    states = ('CONFIRMING READY READY READY READY READY STALE STALE OFFLINE CONFIRMING READY '
              'STARTING STARTING CONFIRMING READY FAULT CONFIRMING READY').split()
    if (report['counts'] != expected or [r['state'] for r in report['trace']] != states or
            not report['trace'][8]['bus_active']):
        raise ValueError('simulated heartbeat regression')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    sim = subs.add_parser('selftest', help='run deterministic simulated events')
    log = subs.add_parser('replay', help='replay a local simulated JSONL file')
    log.add_argument('--log', type=Path, required=True)
    for sub in (sim, log):
        sub.add_argument('--out', type=Path, help='new directory for evidence')
    args = parser.parse_args()
    try:
        if args.command == 'selftest':
            raw = ''.join(json.dumps(e, sort_keys=True) + '\n' for e in fixture()).encode()
        else:
            if args.log.suffix.lower() != '.jsonl' or not args.log.is_file():
                raise ValueError('expected a regular .jsonl file')
            raw = args.log.read_bytes()
        report = replay(json.loads(line) for line in raw.decode('utf-8-sig').splitlines())
        report.update(input_sha256=hashlib.sha256(raw).hexdigest(),
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      mode=args.command)
        if args.command == 'selftest':
            selftest(report)
            report['status'] = 'SIMULATION_PASS'
        else:
            report['status'] = 'REPLAY_COMPLETE'
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / 'events.jsonl').write_bytes(raw)
            (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({k: v for k, v in report.items() if k != 'trace'}, sort_keys=True))


if __name__ == '__main__':
    main()
