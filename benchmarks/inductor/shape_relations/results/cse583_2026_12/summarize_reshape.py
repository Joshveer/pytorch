import csv
import json
import statistics
from pathlib import Path

path = Path("reshape-investigation")
rows = []
for name in ("small","large","control","rank5","cross","reverse"):
    rec = json.loads((path/f"expand-{name}.json").read_text())
    rows.append(dict(device="M2",case=name,team_us=rec["median_us"]["team"],
                     candidate_us=rec["median_us"]["expand"],speedup=rec["paired_speedup"]["expand"][1],
                     pass1="",pass2="",method="median paired ratio"))
for device in ("a40","blackwell"):
    folder = Path("reshape-cuda") / device
    if not (folder/"team-2.jsonl").exists():
        continue
    checks=json.loads((folder/"expand-checks.json").read_text())
    assert len(checks)==24 and sum(r.get("gradient")=="pass" for r in checks)==18
    records = {}
    for f in sorted(folder.glob("*.jsonl")):
        for r in map(json.loads, f.open()):
            records.setdefault(r["name"],{}).setdefault(r["variant"],[]).append(r)
    assert len(records)==6
    for name,variants in records.items():
        medians = {}
        ratios = [a["median"]/b["median"] for a,b in zip(variants["team"], variants["expand"],strict=True)]
        assert len(ratios)==2
        for variant, runs in variants.items():
            medians[variant] = statistics.median(t for r in runs for t in r["samples"])
        rows.append(dict(device=device,case=name,team_us=medians["team"],candidate_us=medians["expand"],
                         speedup=medians["team"]/medians["expand"], pass1=ratios[0],pass2=ratios[1],method="ratio of pooled medians"))
with open("reshape-summary.csv","w",newline="") as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["device"], r["case"], round(r["speedup"],3))
