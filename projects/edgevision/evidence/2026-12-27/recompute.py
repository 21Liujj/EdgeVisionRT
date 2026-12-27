"""Recompute the milestone from the small, versioned extracts next to this file."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("last", "six", "constant", "rubric")


def read_csv(name, meta):
    path = ROOT / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["checksums"][name]:
        raise ValueError(f"Checksum mismatch for {name}")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def scores(rows, bootstrap):
    groups = sorted({int(r["group"]) for r in rows})
    counts = (len(rows), len({r["val_row"] for r in rows}), len(groups),
              len({r["video_digest16"] for r in rows}))
    if counts != (130, 130, 28, 77):
        raise ValueError(f"Unexpected split: {counts}")
    for row in rows:
        row["constant"] = "3"
        for key in ("reference", *METHODS):
            value = row[key]
            if key != "reference" and value == "UNKNOWN":
                row[key] = None
            elif value in {"1", "2", "3", "4", "5"}:
                row[key] = int(value)
            else:
                raise ValueError(f"Unexpected {key}: {value}")
    positives = sum(r["reference"] == 5 for r in rows)
    print(f"{len(rows)} rows, {len(groups)} groups, {counts[3]} videos")
    for key in METHODS:
        answered = [r for r in rows if r[key] is not None]
        exact = sum(r[key] == r["reference"] for r in answered)
        tp = sum(r[key] == r["reference"] == 5 for r in answered)
        fp = sum(r[key] == 5 and r["reference"] != 5 for r in answered)
        print(f"{key}: answered={len(answered)}, exact={exact}, "
              f"TP={tp}/{positives}, FP={fp}/{len(rows)-positives}, "
              f"grade3={sum(r[key] == 3 for r in answered)}")
    if bootstrap:
        import numpy as np
        draws = np.random.default_rng(20261227).integers(
            0, len(groups), size=(100000, len(groups)))
    for new, base, require in (("six", "last", "last"), ("six", "constant", "last"),
                               ("six", "constant", "six"), ("rubric", "six", "six")):
        paired = [r for r in rows if all(r[k] is not None for k in (new, base, require))]
        totals = {g: [0, 0, 0] for g in groups}
        for r in paired:
            item = totals[int(r["group"])]
            item[0] += abs(r[new] - r["reference"])
            item[1] += abs(r[base] - r["reference"])
            item[2] += 1
        a, b, n = map(sum, zip(*totals.values()))
        line = (f"{new}-{base} (require {require}, n={n}): "
                f"MAE {b/n:.3f} -> {a/n:.3f}, delta={(a-b)/n:+.3f}")
        if bootstrap:
            # Resample entire source trajectories, including zero-coverage groups.
            x, y, w = np.asarray(list(totals.values())).T
            denom = w[draws].sum(axis=1)
            numer = (x-y)[draws].sum(axis=1)
            valid = denom > 0
            lo, hi = np.quantile(numer[valid]/denom[valid], [.025, .975])
            line += f", cluster 95% [{lo:+.3f}, {hi:+.3f}]"
        print(line)


def deadlines(rows, timing, meta):
    """Post-hoc sensitivity, not a camera-to-actuator latency measurement."""
    by_id = {r["val_row"]: r for r in timing}
    if len(by_id) != len(timing) or set(by_id) != {r["val_row"] for r in rows}:
        raise ValueError("Timing IDs disagree with the ratings")
    for key in ("last", "six", "rubric"):
        ticks = [int(by_id[r["val_row"]][key + "_100ns"]) for r in rows]
        p50 = statistics.median(ticks) / 10000
        p95 = sorted(ticks)[math.ceil(.95 * len(ticks))-1] / 10000
        if any(abs(v - meta["jetson"][key][name]) > .0001 for v, name in
               [(p50, "request_p50_ms"), (p95, "request_p95_ms")]):
            raise ValueError("Timing summary mismatch")
        print(f"{key} service ms P50={p50:.2f} P95={p95:.2f}")
        for budget in (300, 350):
            on_time = [r for r, t in zip(rows, ticks) if t <= budget * 10000]
            correct = sum(r[key] == r["reference"] for r in on_time)
            print(f"  <= {budget} ms: returned={len(on_time)}, "
                  f"answered={sum(r[key] is not None for r in on_time)}, "
                  f"exact={correct}/{len(rows)}")


def hardware(rows, meta):
    board = meta["board"]
    sessions = board["session_summary"]
    expected = {s["generation"]: s["accepted_pairs"] for s in sessions}
    if Counter(int(r["generation"]) for r in rows) != expected:
        raise ValueError("Session counts disagree")
    ids = [int(r["request_number"]) for r in rows]
    requests = board["counts"]["time_requests"]
    missing = sorted(set(range(1, requests + 1)) - set(ids))
    if len(ids) != len(set(ids)) or len(ids) + len(missing) != requests:
        raise ValueError("Invalid request numbers")
    print(f"TIME: {len(rows)}/{requests}, unmatched={missing}")
    for key in ("host_rtt_us", "service_us"):
        values = sorted(int(r[key]) for r in rows)
        print(key, "nearest-rank P50/P95/P99",
              [values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)])
    for s in sessions:
        gen = s["generation"]
        times = sorted(int(r["requested_since_first_us"]) for r in rows
                       if int(r["generation"]) == gen)
        span = times[s["first_estimate_after_pairs"] - 1] - times[0]
        print(f"generation {gen}: request span {span/1000:.3f} ms, "
              f"logged HELLO to ACK/estimate {s['hello_to_ack_ms']}/"
              f"{s['hello_to_estimate_ms']} ms")
    print("IMU summary:", {k: sum(s[k] for s in sessions)
                           for k in ("imu_samples", "valid_samples", "estimated_samples")})
    cases = meta["bench_only"]["rtu"]
    wire = [c for c in cases if c["wire"] == "OK"]
    print(f"PTY: {len(cases)} cases, {len(wire)} wire OK, "
          f"{sum(c['accepted'] for c in cases)} accepted, "
          f"filtered={[c['policy'] for c in wire if not c['accepted']]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="requires NumPy")
    args = parser.parse_args()
    metadata = json.loads((ROOT / "measurements.json").read_text(encoding="utf-8"))
    ratings = read_csv("ratings.csv", metadata)
    scores(ratings, args.bootstrap)
    deadlines(ratings, read_csv("service.csv", metadata), metadata)
    hardware(read_csv("uart.csv", metadata), metadata)
