"""Regenerate models/summary.csv and models/results.html from raw model runs."""
import csv
import html
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent / "models"
DEVICES = {
    "Apple M2": "mps-*.jsonl",
    "NVIDIA A40": "a40/cuda-*.jsonl",
    "RTX PRO 6000 Blackwell": "blackwell/cuda-*.jsonl",
}
ARMS = {"base": "c7963399", "team": "b5a0aeeb"}
PASSES = ("1", "2")
STREAMS = ("fixed", "mixed")


def read_records():
    records = {}
    issues = []
    for device, pattern in DEVICES.items():
        for path in sorted(ROOT.glob(pattern)):
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                source = f"{path.relative_to(ROOT)} line {number}"
                try:
                    data = json.loads(line)
                    key = (device, data["name"], data["dynamic"], data["revision"], str(data["repeat"]))
                except (json.JSONDecodeError, KeyError, TypeError):
                    issues.append(f"{source} could not be read.")
                    continue
                if key in records:
                    issues.append(f"{source} duplicates another record. Both are excluded.")
                    records[key] = {"error": "duplicate"}
                    continue
                if data["device"] != path.name.split("-")[0]:
                    issues.append(f"{source} has a mismatched device.")
                    data = {"error": "device mismatch"}
                records[key] = data
    return records, issues


def status(data):
    if not data:
        return "missing"
    if "error" in data:
        return "error"
    if not data.get("correct") or any(t["failures"] for t in data.get("transitions", [])):
        return "mismatch"
    if [t.get("length") for t in data.get("transitions", [])] != [128, 64, 256, 128]:
        return "incomplete"
    for stream in STREAMS:
        samples = data.get(stream + "_samples", [])
        if len(samples) != 11 or not all(math.isfinite(x) and x > 0 for x in samples):
            return "incomplete"
    return "pass"


def summarize(records, device, name, dynamic):
    row = dict(device=device, model=name, shapes="dynamic" if dynamic else "static")
    sample_sets = {stream: {"base": [], "team": []} for stream in STREAMS}
    complete = True
    for repeat in PASSES:
        pair = {arm: records.get((device, name, dynamic, rev, repeat))
                for arm, rev in ARMS.items()}
        valid = True
        for arm, data in pair.items():
            prefix = f"{arm}_{repeat}_"
            state = status(data)
            row[prefix + "status"] = state
            valid &= state == "pass"
            data = data or {}
            transitions = data.get("transitions", [])
            row[prefix + "native"] = data.get("native", "")
            row[prefix + "graphs"] = data.get("graphs", "")
            row[prefix + "graph_sequence"] = " → ".join(str(t["graphs"]) for t in transitions)
            row[prefix + "failed_elements"] = sum(t["failures"] for t in transitions) if transitions else ""
            row[prefix + "max_abs"] = max((t["max_abs"] for t in transitions), default="")
            row[prefix + "first_s"] = data["first_s"] if state == "pass" else ""
            row[prefix + "stream_s"] = sum(t["elapsed_s"] for t in transitions) if state == "pass" else ""
        fields = ("native", "lengths", "batch", "depth", "width", "heads", "vocab",
                  "parameters", "dtype", "tolerance")
        if valid and any(pair["base"].get(f) != pair["team"].get(f) for f in fields):
            valid = False
            row[f"team_{repeat}_status"] = "setup differs"
        complete &= valid
        for stream in STREAMS:
            key = f"{stream}_ratio_{repeat}"
            row[key] = ""
            if valid:
                a, b = (pair[arm][stream + "_samples"] for arm in ARMS)
                row[key] = median(a) / median(b)
                sample_sets[stream]["base"].extend(a)
                sample_sets[stream]["team"].extend(b)
    row["status"] = "pass" if complete else "excluded"
    for stream, arms in sample_sets.items():
        for arm, samples in arms.items():
            row[f"{arm}_{stream}_us"] = median(samples) if complete else ""
        row[f"{stream}_ratio"] = median(arms["base"]) / median(arms["team"]) if complete else ""
    return row


def show(value, digits=2, unit=""):
    return f"{value:,.{digits}f}{unit}" if value != "" else "—"


def table(headers, body):
    titles = "".join(f"<th>{html.escape(title)}</th>" for title in headers)
    lines = ["<section><table><thead><tr>", titles, "</tr></thead><tbody>"]
    for cells in body:
        lines.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in cells) + "</tr>")
    return "".join(lines) + "</tbody></table></section>"


def report(rows, issues):
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CSE 583 · Transformer inference</title><style>
body{font:16px/1.5 system-ui;color:#172e38;max-width:1140px;margin:4vw auto;padding:0 24px}
p{max-width:86ch}h1,h2{letter-spacing:-.025em;line-height:1.2}h2{margin-top:2em}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #d5e1e1;padding:6px 9px;white-space:nowrap}
td:nth-child(-n+3),th:nth-child(-n+3){text-align:left}th{background:#eaf1f2}section{overflow-x:auto}
small{color:#47626b}@media print{body{margin:0;padding:0;font-size:10pt}table{font-size:7.5pt}
td,th{padding:2px}section{overflow:visible}h2{break-after:avoid}tr{break-inside:avoid}}
</style><small>CSE 583 · INDUCTOR</small><h1>Transformer inference with changing prompt lengths</h1>
<p>Each call maps two token sequences to full-vocabulary logits. Both randomly initialized decoders have 3,742,720 parameters, two causal attention blocks, eight heads, width 256 and a vocabulary of 4,096. The XSA variant projects the attention result away from the normalized value vector in each head. Both use FP32, fixed head count and equal query and value head counts.</p>''']
    passed = sum(r["status"] == "pass" for r in rows)
    unavailable = sum(all(r[f"{arm}_{trial}_status"] == "missing" for arm in ARMS for trial in PASSES) for r in rows)
    page.append(f"<p><b>{passed} of {len(rows)-unavailable} measured comparisons</b> passed every eager-output check in both compiler orders. {unavailable} additional comparisons were unavailable. Each comparison uses baseline c7963399 and team revision b5a0aeeb. A ratio above 1 means the team version ran faster. Dashes mark unavailable or excluded results.</p>")
    page.append("<p>Each median pools 22 blocks of 12 forward calls per compiler. The two pass ratios show how the result changed between processes. Both streams were warmed before measurement. Each block includes host dispatch and a wait for GPU completion.</p>")
    for stream, title in [("mixed", "Mixed lengths · 128, 64, 256, 128"), ("fixed", "Fixed length · 128")]:
        page.append(f"<h2>{title}</h2>")
        body = []
        for r in rows:
            body.append([r["device"], r["model"], r["shapes"],
                         show(r[f"base_{stream}_us"], 1), show(r[f"team_{stream}_us"], 1),
                         show(r[f"{stream}_ratio"], 3, "×"),
                         *(show(r[f"{stream}_ratio_{n}"], 3, "×") for n in PASSES)])
        page.append(table(["Device", "Model", "Shapes", "Base µs", "Team µs",
                           "Base / team", "Pass 1", "Pass 2"], body))
    page.append("""<h2>Graph reuse and startup cost</h2>
<p>Dynamic compilation marks only sequence length as variable. Static compilation can produce a separate graph for each length. Read each graph sequence as the cumulative count after 128, 64, 256 and 128 tokens. First-call time includes compilation and execution. First-stream time adds the three following calls and captures any additional compilations. Startup measurements can share library and compiler caches within each process, so interpret them as observed startup costs. No new graph was allowed during warm timing.</p>""")
    body = []
    for r in rows:
        for n in PASSES:
            def both(field, digits=None):
                values = [r[f"{arm}_{n}_{field}"] for arm in ARMS]
                return " / ".join(show(x, digits) if digits is not None else str(x or "—") for x in values)
            body.append([r["device"], r["model"], r["shapes"], n, both("status"),
                         both("graph_sequence"), both("first_s", 3), both("stream_s", 3)])
    page.append(table(["Device", "Model", "Shapes", "Pass", "Base / team", "Graphs (base / team)",
                       "First s", "Stream s"], body))
    page.append("<h2>Scope and correctness</h2><p>The inputs are synthetic. These measurements cover forward inference, including the readout for every token. They exclude text processing, KV caching, generation loops and training. The comparison checks all logits against eager execution at each length with absolute and relative tolerances of 0.0002. Any failed pass excludes its pair from that pass’s ratios and prevents publication of pooled ratios. The CSV records numerical errors, native revisions and graph counts.</p>")
    for issue in issues:
        page.append(f"<p>{html.escape(issue)}</p>")
    return "\n".join(page) + "</html>\n"


def main():
    ROOT.mkdir(exist_ok=True)
    records, issues = read_records()
    rows = [summarize(records, device, name, dynamic) for device in DEVICES
            for name in ("decoder", "decoder-xsa") for dynamic in (True, False)]
    with (ROOT / "summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "results.html").write_text(report(rows, issues))
    for row in rows:
        print(row["device"], row["model"], row["shapes"], row["status"],
              "mixed", show(row["mixed_ratio"], 3), "fixed", show(row["fixed_ratio"], 3))


if __name__ == "__main__":
    main()
