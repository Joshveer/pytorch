"""Rebuild the timing report with Python 3.10+ from the project-eval JSONL files."""
import csv
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = "c7963399"
TEAM = "b5a0aeeb"
STREAMS = {
    "stats-mixed": ["unequal", "equal"],
    "products-0": ["second unequal", "first unequal", "both unequal", "both equal"],
    "products-1": ["second unequal", "first unequal", "both unequal", "both equal"],
}
DEVICES = [("Apple M2", ROOT, "mps"), ("A40", ROOT, "cuda")]
if list((ROOT / "blackwell").glob("cuda-*.jsonl")):
    DEVICES.append(("RTX PRO 6000", ROOT / "blackwell", "cuda"))


def read_device(directory, backend):
    results = {}
    for run in ("1", "2"):
        for revision in (BASE, TEAM):
            path = directory / f"{backend}-{revision}-{run}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(rows) == 46, path
            for row in rows:
                assert (row["device"], row["revision"], row["repeat"]) == (backend, revision, run)
                key = row["name"], row["dynamic"]
                group = results.setdefault(key, {})
                assert (run, revision) not in group
                group[run, revision] = row
    for group in results.values():
        assert len(group) == 4
        assert len({row["native"] for row in group.values()}) == 1
        assert len({str(row["shapes"]) for row in group.values()}) == 1
    return results


def write_csv(filename, rows):
    with (HERE / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calls(extra_ms, saving_us):
    if extra_ms <= 0:
        return "no measured penalty"
    if saving_us <= 0:
        return "no warm gain"
    return math.ceil(1000 * extra_ms / saving_us)


def measure(device, name, dynamic, run, group):
    baseline, team = (group[run, rev] for rev in (BASE, TEAM))
    assert len(team["transitions"]) == len(baseline["transitions"])
    first_ms = (team["first_s"] - baseline["first_s"]) * 1000
    delta_us = baseline["us"] - team["us"]
    transition_ms = 0
    for i, (a, b) in enumerate(zip(baseline["transitions"], team["transitions"])):
        transition_ms += (b[1] - a[1]) * 1000
        transitions.append(dict(
            device=device, name=name, run=run, position=i+1,
            widths=STREAMS[name][i], base_graphs=a[0], team_graphs=b[0],
            base_ms=a[1]*1000, team_ms=b[1]*1000,
        ))
    return dict(
        device=device, name=name, dynamic=dynamic, run=run,
        base_first_ms=baseline["first_s"]*1000, team_first_ms=team["first_s"]*1000,
        first_extra_ms=first_ms, base_warm_us=baseline["us"], team_warm_us=team["us"],
        warm_saving_us=delta_us, initial_payback_calls=calls(first_ms, delta_us),
        transition_extra_ms=transition_ms, combined_extra_ms=first_ms + transition_ms,
        combined_payback_calls=calls(first_ms + transition_ms, delta_us),
    )


def table(columns, rows):
    header = "".join(f"<th>{s}</th>" for s in columns)
    body = "".join("<tr>" + "".join(f"<td>{s}</td>" for s in row) + "</tr>" for row in rows)
    return f"<div><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>"


def span(values):
    return f"{min(values):.1f}–{max(values):.1f}"


costs, transitions, first_rows, stream_rows, excluded = [], [], [], [], []
for device, directory, backend in DEVICES:
    results = read_device(directory, backend)
    for (name, dynamic), group in sorted(results.items()):
        if not all(row.get("correct") for row in group.values()):
            excluded.append((device, name, dynamic))
            continue
        for run in ("1", "2"):
            costs.append(measure(device, name, dynamic, run, group))
    for dynamic in (True, False):
        subset = [r for r in costs if r["device"] == device and r["dynamic"] == dynamic]
        names = sorted({r["name"] for r in subset})
        def medians(metric):
            return [median(r[metric] for r in subset if r["name"] == label) for label in names]
        first_rows.append([
            device, "Dynamic" if dynamic else "Static", len(names),
            *(f"{median(medians(metric)):.1f}" for metric in
              ("base_first_ms", "team_first_ms", "first_extra_ms")),
        ])
    for name in STREAMS:
        runs = [r for r in costs if r["device"] == device and r["name"] == name and r["dynamic"]]
        if not runs:
            continue
        events = [x for x in transitions if x["device"] == device and x["name"] == name]
        triggers = []
        for r in runs:
            previous = 1
            for x in events:
                if x["run"] != r["run"]:
                    continue
                if x["team_graphs"] > previous:
                    triggers.append(x)
                previous = x["team_graphs"]
        payback = " / ".join(f"{v:,}" if isinstance(v, int) else v for v in
                             [r["combined_payback_calls"] for r in runs])
        stream_rows.append([
            device, name, ", ".join(sorted({x["widths"] for x in triggers})) or "none",
            span([x["team_ms"] for x in triggers]) if triggers else "—",
            " / ".join(f'{r["warm_saving_us"]:.2f}' for r in runs), payback,
        ])

write_csv("costs.csv", costs)
write_csv("transitions.csv", transitions)
first_table = table(["GPU", "Shapes", "Cases", "Base ms", "Team ms", "Paired Δ ms"], first_rows)
stream_table = table(["GPU", "Case", "Graph added on", "That call, ms", "Saved µs per warm call",
                      "Estimated extra calls to break even"], stream_rows)
excluded_names = ", ".join(sorted({name for _, name, _ in excluded})) or "none"
html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>First-call and shape-switch costs</title>
<style>body{{max-width:1080px;margin:4vw auto;padding:0 20px;color:#172e38;font:16px/1.55 system-ui}}
h1,h2{{line-height:1.18}}p{{max-width:82ch}}div{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{text-align:right;padding:9px;border-bottom:1px solid #cbd9df;font-variant-numeric:tabular-nums}}
th{{background:#eaf1f2}}td:first-child,th:first-child{{text-align:left}}td{{white-space:nowrap}}
a{{color:#006450}}@media print{{table{{font-size:9pt}}td,th{{padding:4px}}div{{overflow:visible}}}}</style>
<h1>When does a faster kernel pay for compiling another graph?</h1>
<p>On the A40, the team compiler saved about 7–8 microseconds per warm call in the statistics example.
The first unequal input took more than half a second because the compiler built a second graph.
That one event can dominate a short run.</p>
<h2>Time to the first result</h2>
{first_table}
<p>Each column shows a median across workloads after averaging the two process orders per workload.
Δ is the median of the within-case differences, so it can differ from subtracting the first two columns.
Positive Δ means the team took longer. Only cases passing all output and gradient checks in both revisions and runs are included.
Excluded workloads across devices and modes were {excluded_names}.</p>
<p>First-call time starts before <code>torch.compile</code> and ends after the first synchronized execution.
It includes tracing, compilation, kernel launches and any first-use initialization. XSA and GroupNorm include backward.
The suite resets Dynamo between cases and uses fresh cache directories per compiler process.
Caches can warm across cases in a process. Dynamic always ran before static, and the first small softmax case pays process startup effects. These measurements cannot isolate compiler CPU time.</p>
<h2>Cost when widths stop matching</h2>
{stream_table}
<p>Each row starts with matching widths. The statistics case goes from 512 and 512 to 512 and 520, then returns to equal.
The product cases use two independent operations. The larger one comes first in products-0 and second in products-1.
We changed the second pair alone, then the first pair alone, then both, then neither. The graph count records calls to the Inductor backend.
The “graph added” column identifies the observed transition, without attributing it to a particular guard expression.</p>
<p>On M2 and A40 the first pair becoming unequal triggered an extra graph in <em>both</em> product orderings in this suite.
Both orderings reuse the same function and compiler process. This differs from the separate-process M2 test and warrants checking cache reuse before interpreting guard choice.</p>
<h2>What the estimate assumes</h2>
<p>For each run, we sum the extra time the team took on the first call and on the exact sequence of shape changes.
We divide that difference by the time saved per matching-width warm call and round up. The two values separated by a slash
correspond to the two process orders. A negative saving means the team ran slower. When the initial and transition costs
are already lower, there is no measured penalty to recover. These estimates assume the same warm throughput and no further
shape changes. Each transition was observed just once per run. The warm throughput uses 11 blocks of 12 queued calls per run,
whereas individual transitions include synchronization. Treat break-even counts as scenarios, not guaranteed thresholds.</p>
<p>Base <code>{BASE}</code> and team <code>{TEAM}</code> use matching native binaries within each device.
Rebuild with <code>python3 costs/analyze.py</code> from the project-eval directory. See
<a href="costs.csv">per-run cost calculations</a> and <a href="transitions.csv">individual transitions</a>.</p></html>"""
(HERE / "results.html").write_text(html)
for row in first_rows + stream_rows:
    print(*row)
