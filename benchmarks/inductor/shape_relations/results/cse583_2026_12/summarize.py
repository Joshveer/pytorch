import csv
import json
import statistics as stats
from pathlib import Path

rows = {}
for path in sorted(Path(".").glob("*-????????-?.jsonl")):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["device"], row["name"], row["dynamic"]
        rows.setdefault(key, {}).setdefault(row["revision"], []).append(row)

def metrics(runs):
    if len(runs) != 2 or any("error" in r for r in runs):
        return {"status": "incomplete"}
    samples = [x for r in runs for x in r["samples"]]
    q1, _, q3 = stats.quantiles(samples, n=4)
    return dict(status="pass" if all(r["correct"] for r in runs) else "mismatch",
                median_us=round(stats.median(samples), 3), q1_us=round(q1, 3), q3_us=round(q3, 3),
                first_s=round(stats.median(r["first_s"] for r in runs), 4),
                kernels="/".join(str(r["kernels"]) for r in runs),
                graphs="/".join(str(r["graphs"]) for r in runs),
                output_failures=max(sum(n for n,_ in r["outputs"]) for r in runs),
                gradient_failures=max(sum(n for n,_ in r["gradients"]) for r in runs))

results = []
for (device, name, dynamic), arms in sorted(rows.items()):
    baseline, team = [arms.get(version, []) for version in ("c7963399", "b5a0aeeb")]
    result = dict(device=device, workload=name, dynamic=dynamic)
    for tag, runs in [("base", baseline), ("team", team)]:
        result.update({tag+"_"+k:v for k,v in metrics(runs).items()})
    if result["base_status"] == result["team_status"] == "pass":
        result["speedup"] = round(result["base_median_us"]/result["team_median_us"], 3)
        for a,b in zip(baseline, team, strict=True):
            assert a["native"] == b["native"] and a["repeat"] == b["repeat"]
            result["run"+a["repeat"]] = round(a["us"]/b["us"], 3)
    results.append(result)
with open("summary.csv", "w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
    writer.writeheader()
    writer.writerows(results)
for r in results:
    if r["dynamic"]:
        print(r["device"], r["workload"], *(r.get(k, "-") for k in ("base_status","team_status","base_median_us","team_median_us","speedup","run1","run2","base_graphs","team_graphs")))
