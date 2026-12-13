from pathlib import Path
import csv
import json

directory = Path(__file__).resolve().parent
rows = []
for label, prefix in [('M2','mps'),('A40','a40/cuda'),('Blackwell','blackwell/cuda')]:
    files = [directory / (prefix + "-" + rev + ".jsonl") for rev in ('c7963399','b5a0aeeb')]
    if not all(f.exists() for f in files):
        continue
    for a,b in zip(*(map(json.loads, f.open()) for f in files), strict=True):
        assert a["input_hash"] == b["input_hash"] and a["model"]==b["model"] and a["seed"]==b["seed"]
        row = dict(device=label, variant=a["model"], seed=a["seed"], identical_outputs=a["compiled_hash"][:3]==b["compiled_hash"][:3],
                   identical_gradients=a["compiled_hash"][3:]==b["compiled_hash"][3:])
        for tag in ("vs_eager","vs_fp32","eager_vs_fp32"):
            row[tag+"_output_mismatches"] = sum(x["mismatches"] for x in b[tag][:3])
            row[tag+"_gradient_mismatches"] = sum(x["mismatches"] for x in b[tag][3:])
        rows.append(row)
with (directory/"summary.csv").open("w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
