"""Summarize matching TensorRT trtexec timing, layer and separate profile exports."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def quantiles(rows, key):
    values = sorted(sample[key] for sample in rows)
    check(values and all(math.isfinite(v) and v >= 0 for v in values), key)
    return {f"p{p}": values[math.ceil(len(values)*p/100)-1] for p in (50, 95, 99)}


def collect(source, repeats):
    check(repeats > 0, "expected at least one run")
    runs, per_layer = [], []
    for index in range(1, repeats+1):
        files = {}
        hashes = {}
        for kind in ("layers", "profile", "times"):
            path = source / f"{kind}-{index}.json"
            data = path.read_bytes()
            files[kind] = json.loads(data)
            hashes[path.name] = hashlib.sha256(data).hexdigest()
        layers = files["layers"]["Layers"]
        names = [item if isinstance(item, str) else item["Name"] for item in layers]
        check(files["profile"], "empty or ambiguous profile")
        count = files["profile"][0]["count"]
        rows = files["profile"][1:]
        check(count > 0 and names and len(names) == len(set(names)), "empty or ambiguous profile")
        check([x["name"] for x in rows] == names, "layer and profile order disagree")
        if not per_layer:
            per_layer = [{"index": j, "name": name} for j, name in enumerate(names)]
        check(names == [item["name"] for item in per_layer], "engine layers changed")
        check(abs(sum(x["percentage"] for x in rows) - 100) < 0.1, "incomplete profile")
        for item, row, layer in zip(per_layer, rows, layers):
            if isinstance(layer, dict):
                details = {"type": layer["LayerType"]}
                for field in ("Inputs", "Outputs"):
                    details[field] = " | ".join(x.get("Format/Datatype", "") for x in layer[field])
                for key, value in details.items():
                    check(item.setdefault(key, value) == value, "profile formats changed")
            for key in ("averageMs", "medianMs", "percentage"):
                value = row[key]
                check(math.isfinite(value) and value >= 0, key)
                item[f"{key}_{index}"] = value
        runs.append(dict(run=index, files=hashes, timed_count=len(files["times"]),
                         profiled_count=count, positive_entries=sum(x["averageMs"] > 0 for x in rows),
                         reformat_name_pct=sum(x["percentage"] for x in rows if "Reformatting" in x["name"]),
                         reformat_type_pct=(sum(row["percentage"] for row, layer in zip(rows, layers)
                                                if layer["LayerType"] == "Reformat")
                                            if all(isinstance(layer, dict) for layer in layers) else None),
                         timings={k: quantiles(files["times"], k)
                                  for k in ("computeMs", "latencyMs", "h2dMs", "d2hMs")}))
    for row in per_layer:
        row["median_of_run_means_ms"] = statistics.median(
            row[f"averageMs_{j}"] for j in range(1, repeats+1))
    return runs, per_layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path, help="new directory")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    runs, rows = collect(args.source, args.repeats)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "layers.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_bytes((json.dumps(
        runs, indent=2, allow_nan=False) + "\n").encode())
    print(f"{len(rows)} engine entries. Largest median of run means:")
    for item in sorted(rows, key=lambda x: -x["median_of_run_means_ms"])[:5]:
        print(item["median_of_run_means_ms"], item["name"])


if __name__ == "__main__":
    main()
