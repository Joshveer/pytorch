import csv
import json
from pathlib import Path

root = Path(__file__).parent
for folder in sorted(root.iterdir()):
    if not (folder/"measurements.jsonl").exists():
        continue
    records = list(map(json.loads,(folder/"measurements.jsonl").open()))
    assert len(records)==42 and all(len(x["samples"])==12 for x in records)
    with (folder/"summary.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["workload","dynamic","base_us","team_us","q1","speedup","q3","base_definitions","team_definitions","base_launches","team_launches"])
        for row in records:
            writer.writerow([row["name"],row["dynamic"],row["base_us"],row["team_us"],*row["quartiles"],
                             row["base_kernels"],row["team_kernels"],row["base_launches"],row["team_launches"]])
    layout=list(map(json.loads,(folder/"layout.jsonl").open()))
    assert len(layout)==8 and all(x["values"] and x.get("aliasing",True) and x.get("metadata",True) for x in layout)
