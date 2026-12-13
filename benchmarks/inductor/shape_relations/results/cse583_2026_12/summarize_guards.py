from pathlib import Path
import csv
import json
import statistics
import html

root = Path(__file__).resolve().parent
rows = []
for path in sorted((root/'two-guards').glob('mps-*.jsonl')):
    records = list(map(json.loads, path.open()))
    assert len(records) == 9
    result = records[-1]
    for record in records[:-1]:
        name = record["name"]
        position, matches = name.split('-')
        row = {k: result[k] for k in ("order", "trial", "variant", "graphs")}
        row.update(large=position, matches=matches, setup_s=record["setup"],
                   median_us=result["median"][name])
        rows.append(row)
assert len(rows) == 144
with (root/'two-guards/measurements.csv').open('w',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><title>Which width does Inductor guard?</title>
<style>body{font:16px/1.55 system-ui;color:#193640;max-width:940px;margin:4vw auto;padding:0 24px}p{max-width:80ch}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:7px;border-bottom:1px solid #bfd0d5}
th{background:#e3f2f3}td:first-child,th:first-child{text-align:left}h2{margin-top:2em}</style>
<a href="results.html">All benchmarks</a>
<h1>What happens when the larger table changes?</h1>
<p>Each of two independent operations multiplies a row of numbers together and uses the result to scale a second row. Within a pair, matching row widths can unlock faster code. One operation uses a 1024 × 257 table and the other uses 23 × 48. We exchange their sizes while preserving the width matches.</p>
<h2>The compiled function keeps its first choice</h2>
<p>Each row below uses one live compiled function on Apple M2, with matching widths in both operations. Each ordering passed the eager comparison for original, swapped and original sizes. Each used one graph. Values are median microseconds per call over 24 blocks of 48 calls. We alternated the two sizes within a process.</p>''']
def add(headers, data):
    page.append('<table><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr>')
    for row in data:
        page.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>')
    page.append('</table>')

stream = []
for f in sorted((root/'streams').glob("mps-*.json")):
    r = json.loads(f.read_text())
    assert r['graphs']==1
    stream.append([r['order'],r['speculation'],*[round(r['median'][k],2) for k in ['first','second']]])
add(["Initially larger","Speculation","First larger (µs)","Second larger (µs)"],stream)
page.append('''<h2>Reusing cached code has the same effect</h2>
<p>We reset Dynamo between the two sizes. With the compiler cache enabled, the second size reused the first choice. With caches disabled, each fresh compilation chose the larger table. To infer which equality was guarded, we changed only the second width match, then only the first. The first mismatch that triggered a new graph identifies the guarded pair. All four combinations of matching widths passed for each case.</p>''')
for device,folder in [('M2',root/'guards'),('Blackwell',root/'blackwell/guards')]:
    observed = []
    for f in sorted(folder.glob('*.jsonl')):
        for r in map(json.loads,f.open()):
            counts = [x[0] for x in r['transitions']]
            assert r["correct"]
            choice = {(1,2,2,2):'first',(2,2,2,2):'second'}.get(tuple(counts),'unresolved')
            observed.append([r['order'],r['cache'], 'first' if r['label']=='products-0' else 'second',
                             r['cache_counts'].get('fxgraph_cache_hit',0),choice,' → '.join(map(str,counts))])
    if observed:
        page.append('<h3>'+device+'</h3>')
        add(["Initial size leader","Cache","Now larger","FX hits","Guarded","Graph counts"],observed)
page.append('''<h2>What if both pairs have to match?</h2>
<p>A local prototype combines two independent candidates into one check. It can optimize both operations when both pairs match. When just one pair matches, the fallback loses an optimization the original scheduler could still use. The tradeoff depends on which shapes arrive together.</p>
<p>On the M2 we compared speculation disabled, the team scheduler, and the local joint check. Each process evaluated eight inputs and checked them against eager execution. Both guarded modes compiled two graphs, versus one with speculation disabled. The table reports both runs in µs per call. Each run used 12 blocks of 32 warm calls. The second pass reversed compiler order. A third starting condition (both mismatched) is included in the CSV.</p>''')
data=[]
for order in ("first","second"):
    for position in ("first","second"):
        for matches, label in [("yy","both"), ("yn","first only"), ("ny","second only"), ("nn","neither")]:
            row=[order,position,label]
            for variant in ("off","team","joint"):
                subset=sorted((r for r in rows if (r["order"],r["large"],r["matches"],r["variant"])==(order,position,matches,variant)),key=lambda r:r['trial'])
                assert len(subset)==2
                row.append(' / '.join(str(round(r["median_us"],1)) for r in subset))
            data.append(row)
add(["Initially larger","Now larger","Widths match","Off","Team","Joint"],data)
page.append('<p><a href="two-guards/measurements.csv">All input timings</a> · <a href="two-guards/joint.patch">Local prototype</a></p></html>')
(root/'guards.html').write_text('\n'.join(page))
