"""Build the public demo with only released numeric evidence. No device access."""
import csv
import json
from pathlib import Path

from j06_display import DisplayPacket

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/2026-12-27"


def read(name):
    with (EVIDENCE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def packet(entry, method, seq):
    visible = int(entry[method + "_boxes"]) > 0
    score = float(entry[method + "_peak"])
    cx, cy, w, h = map(float, entry[method + "_cxcywh"].split())
    box = [round(cx - w/2), round(cy - h/2), round(w), round(h)]
    cls = {"cup": 41, "bottle": 39}[entry["label"]]
    if visible != (score > .25) or int(entry[method + "_argmax"]) != cls:
        raise ValueError("Peak and display rule differ for this example")
    msg = (DisplayPacket(1, seq, 768, 384, *box, round(score*1000), cls, True)
           if visible else DisplayPacket(1, seq, 768, 384))
    verified = DisplayPacket.decode(msg.encode())
    return dict(box=box, score=round(score, 5), count=int(entry[method + "_boxes"]),
                lcd=verified.project(320, 240), wire=msg.encode().hex(), seq=seq)


def build():
    scenarios = []
    ratings = {int(r["val_row"]): r for r in read("ratings.csv")}
    table = read("ptq/droid.csv")
    for n, (row, category) in enumerate([(2196, "cup"), (2494, "cup"), (2396, "bottle")]):
        entry, = [r for r in table if r["label"] == category and str(row) in r["val_rows"].split()]
        r = ratings[row]
        scenarios.append(dict(row=row, target=category, frames=r["frames"],
                              grades=[r["last"], r["six"], r["reference"]],
                              engines=[packet(entry, mode, 2*n+j+1)
                                       for j, mode in enumerate(("fp16", "mixed"))]))
    layers = []
    for variant in ("b16", "q8"):
        rows = read(f"ptq/{variant}/layers.csv")
        layers.append(sorted([(r["name"], float(r["median_of_run_means_ms"])) for r in rows],
                             key=lambda item: -item[1]))
    return dict(cases=scenarios, layers=layers)


if __name__ == "__main__":
    dest = ROOT.parents[1] / "showcase/data.js"
    dest.write_bytes(("const evidence = " + json.dumps(build(), allow_nan=False) + ";\n").encode())
