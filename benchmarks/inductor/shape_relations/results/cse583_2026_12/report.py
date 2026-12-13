import csv
import json
from pathlib import Path
import statistics

rows = list(csv.DictReader(open("summary.csv")))
for r in rows:
    if r["device"] == "cuda":
        r["device"] = "a40"
for r in csv.DictReader(open("blackwell/summary.csv")):
    r["device"] = "blackwell"
    rows.append(r)
assert len(rows) == 138
with open("all-gpus.csv", "w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        exported = dict(row)
        if exported['device'] != 'mps':
            exported['base_kernels'] = exported['team_kernels'] = ''
        writer.writerow(exported)
assert all(r["base_status"] != "incomplete" and r["team_status"] != "incomplete" for r in rows)
page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CSE 583 · Dynamic shape fusion</title>
<style>
body{font:16px/1.5 system-ui;color:#172e38;max-width:1100px;margin:4vw auto;padding:0 24px}
p{max-width:84ch} h1,h2{line-height:1.15;letter-spacing:-.025em}h2{margin-top:2em}
small{color:#47626b}table{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:6px 9px;border-bottom:1px solid #d5e1e1;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{background:#eaf1f2}section{overflow-x:auto}
.good{color:#006450;background:#e1f6ec}.bad{color:#912b14;background:#ffede6}
@media print{body{margin:0;font-size:11pt}table{font-size:8pt}h2{break-after:avoid}tr{break-inside:avoid}section{overflow:visible}}
</style><small>CSE 583 · 11 DECEMBER 2026 · INDUCTOR</small>
<h1>How much does dynamic-shape fusion help?</h1>
<nav><a href="course-notes.txt">Course summary</a> · <a href="costs/results.html">Compilation costs</a> · <a href="models/results.html">Decoder inference</a> · <a href="guards.html">Competing guards</a> · <a href="all-gpus.csv">Full CSV</a> · <a href="figures/workloads.pdf">Figure (PDF)</a></nav>
<p>We compared the project base <b>c7963399</b> with team revision <b>b5a0aeeb</b>. The largest measured gains were in Metal split-head workloads. For medium split-head softmax, the A40 improved from 64.9 to 52.8 µs and Blackwell from 19.1 to 14.6 µs. The same compiler change set hurt Metal reshape performance.</p>
<p>All forward checks in the main 23-workload suite passed on all three GPUs. FP32 gradients passed on GroupNorm and XSA. Both measured revisions disagreed with eager BF16 XSA gradients on all three devices. Those rows are excluded from speedup comparisons.</p>
<p><b>Reading the evidence.</b> The main suite compares original and team code. The prototype below is a separate local change. For graphs that mix sizes, the initial shape can determine which optimization gets reused. The <a href="guards.html">guard experiment</a> tests this directly.</p>
<img style="max-width:100%;width:660px" alt="Primary speedups by device. The following tables give all measurements." src="figures/workloads.png">
<h2>Latest team revision · 7d193ca6</h2>
<p>On December 11, Joshveer fixed storage sharing and observable layout in cat/split optimizations. On the M2 we reproduced two failures out of eight cases on b5a0aeeb. One returned incorrect values and one lost storage sharing and failed the stride/offset check. All eight passed on 7d193ca6. These update timings use the initial shape only. Comparing c7963399 with 7d193ca6 in the two-reduction cases, generated definitions went from two to three, while generated launch sites fell from four to three. The 42 static and dynamic comparisons on the update cover the 21 workloads that passed the earlier numerical checks. The A40 and RTX PRO 6000 primary suite remains pinned to b5a0aeeb.</p>
<p>We compared both team revisions directly in 20 alternating pairs per case. On the six checked workloads the median ratios were 0.989–1.009×, including the linear case. Independent runs against the project baseline can vary considerably. The latest version still produced the slow single-kernel Metal reshape. <a href="updates/7d193ca6/summary.csv">New timings, launch sites and definitions</a> · <a href="updates/7d193ca6/tip-compare.jsonl">Direct comparisons</a></p>
<h2>Which input dimension matters?</h2>
<p>On the M2 we held the timed tensor at 2 × 512 × 512. Each run varied which dimensions the compiler treated as unknown. We checked a second input of size 384 along each variable axis before returning to the timed input. With only length dynamic, both compilers already produced one kernel. With width dynamic, the baseline produced two and the team produced one for all three operations.</p>
<img style="max-width:100%" alt="Length-only speedups of 1.00 to 1.10× compared with width-only speedups of 5.82 to 7.56×" src="figures/dynamic-dimensions.png">
<p><a href="dimensions/sweep.jsonl">Raw paired runs</a> · <a href="figures/dynamic-dimensions.pdf">Figure (PDF)</a></p>
<h2>What carried over to a language model?</h2>
<p>We tested two small, randomly initialized causal decoders on synthetic tokens. Both have two layers, eight heads and 3.74 million parameters. One adds XSA. We changed sequence length while keeping model width fixed. This exercises actual model execution, but several of the microbenchmarks instead vary the hidden width or number of heads.</p>''']
def table(headers, data):
    page.append('<section><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>')
    for row in data:
        page.append('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>')
    page.append('</tbody></table></section>')

model_rows = list(csv.DictReader(open('models/summary.csv')))
table(['GPU','Decoder','Shapes','Base µs','Team µs','Mixed speedup','Graphs, base → team'],
      [[r['device'],r['model'],r['shapes'],round(float(r['base_mixed_us']),1),round(float(r['team_mixed_us']),1),
        f"{float(r['mixed_ratio']):.3f}×",r['base_1_graphs']+' → '+r['team_1_graphs']] for r in model_rows if r['status']=='pass'])
page.append('''<p>Here mixed means sequence lengths 128, 64, 256 and 128, at batch size 2. The dynamic M2 and A40 decoder measurements were close to parity. There is no evidence of a large end-to-end gain on those devices. See the <a href="models/results.html">decoder report</a> for fixed lengths and individual passes.</p>
<h2>Metal validation with alternating runs</h2>
<p>These are the preferred Metal estimates. Baseline and team processes each ran first in six of 12 randomly ordered pairs, with three warmups and 12 timed calls per block. The control was close to 1×. Values below are medians of blockwise ratios with the middle 50% of those ratios. A separate earlier five-case check using 16 pairs is included in the raw files.</p>''')
balanced = list(map(json.loads,open("balanced-metal.jsonl")))
with open("balanced-metal.csv","w",newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["workload","dynamic","base_us","team_us","q1","median","q3","base_kernels","team_kernels"])
    for row in balanced:
        writer.writerow([row["name"],row["dynamic"],row["base_us"],row["team_us"],*row["quartiles"],row["base_kernels"],row["team_kernels"]])
table(["Dynamic case","Base µs","Team µs","Paired ratio","Middle 50%"],
      [[r["name"],round(r["base_us"],1),round(r["team_us"],1),f"{r['quartiles'][1]:.2f}×",f"{r['quartiles'][0]:.2f}–{r['quartiles'][2]:.2f}"]
       for r in balanced if r["dynamic"]])
page.append('<p><a href="balanced-metal.csv">All 42 alternating comparisons, including static shapes</a></p>')
def cross_device_table():
    data = {}
    for row in rows:
        if row["dynamic"] == "True":
            data.setdefault(row["workload"], {})[row["device"]] = row["speedup"]
    output = []
    for name, values in sorted(data.items()):
        ratios = [values[device] for device in ("mps","a40","blackwell")]
        output.append([name] + [f"{float(x):.2f}×" if x else "Grad fail" for x in ratios])
    table(["Dynamic workload", "M2", "A40", "RTX PRO 6000"], output)


page.append("<h2>All three GPUs · primary runs</h2><p>Each value divides the original runtime by the team runtime on the same device. Values above 1 indicate faster execution. These primary runs grouped workloads by revision. The figure at the top uses the more stable alternating Metal measurements and the original NVIDIA results.</p>")
cross_device_table()
page.append("<h2>Replication on Great Lakes</h2><p>Additional runs used fresh processes and reversed compiler order in the second pass. The A40 rejected concurrent CUDA contexts, so these checks use sequential processes. The A40 repeat ran large softmax first. The main suite ran smaller shapes first. The observed ratios differ (1.49× versus 1.04×). The measurements cannot separate compilation history from other run-to-run effects. The two Blackwell XSA passes disagree on the direction of the change, so those estimates are inconclusive.</p>")
repeat_rows = []
for folder, gpu, code in [("repeatA40", "A40", "a40"), ("blackwell/focus", "RTX PRO 6000", "blackwell")]:
    path = Path(folder) / "summary.csv"
    if not path.exists():
        continue
    for item in csv.DictReader(path.open()):
        primary = next(r for r in rows if r["device"] == code and r["dynamic"] == "True" and r["workload"] == item["workload"])
        repeat_rows.append([gpu, item["workload"], primary["speedup"], item["speedup"], item["run1"], item["run2"]])
table(["GPU","Case","Main ratio","Repeat ratio","Repeat 1","Repeat 2"], repeat_rows)
page.append('''<h2>Repairing the reshape regression</h2>
<p>After fusion, a Metal store computed its output address using symbolic division and remainder. A local prototype derives contiguous strides from target dimensions for a restricted class of rank-expanding views. On the large 4-D case the M2 took 97 µs on the project base, 998 µs on b5a0aeeb and 82 µs on the prototype. This is 12.14× relative to the regression and 1.17× relative to the base. The A40 improved by 1.16× relative to b5a0aeeb. All 18 gradient and six layout checks passed on both GPUs.</p>
<p>On the official December 10 nightly the prototype yielded 1.14–1.16× on the large M2 example and retained two kernels. This isolates an indexing benefit even where fusion stays unchanged. <a href="reshape-summary.csv">Timing data</a> · <a href="reshape-investigation/README.txt">Metal investigation</a> · <a href="reshape-investigation/expand.patch">Measured prototype</a></p>
<h2>Where the reshape improvement comes from</h2>
<p>We repeated the large case on 7d193ca6. The team version took 1,034 µs and the prototype took 83 µs, compared with 98 µs on the original baseline. Inference measurements use separate shapes. The cache failure discussed below involves a different condition, where gradients are enabled and shapes change. On the official December 10 nightly, a CPU test using only <code>x.view(y.shape)</code> reduced the number of compiled graphs from two to one. Two valid shapes factor their axes differently. Direct target strides avoid guards on how those axes split up. The matching test module passed 40/40 with the prototype and 39/40 on stock, which failed the new regression. Two additional tests from a newer upstream revision failed across all configurations on the older runtime.</p>
<p><a href="reshape-investigation/acceptance/README.txt">Scope and edge cases</a> · <a href="reshape-investigation/acceptance/issue_repro.py">CPU reproduction</a></p>
<h2>Wrong values after split followed by concatenation</h2>
<p>We also checked the reverse direction of the team’s layout repair. Splitting a transposed matrix and concatenating the pieces should produce a fresh contiguous tensor. After a storage-relative read and addition, eager produced [1, 5, 9, 13], while compiled execution produced [1, 2, 3, 4]. We reproduced this on stable PyTorch 2.15.0, the December 10 nightly, and 7d193ca6. The local prototype checks stride and offset metadata before dropping the copy. We kept the separate output-alias check in a second patch because it overlaps existing upstream work.</p>
<p>On stable 2.15.0 and the December 10 nightly, an offset input gave a squared loss of 14 instead of 126 and four wrong gradients on CPU and Metal. The numerical fix passed 12/12 training cases on each backend on the nightly. <a href="inverse-check/training_repro.py">Training example</a></p>
<p>On CPU and M2, three new tests failed on the original nightly. With the combined patch all six focused tests passed on both devices. The broad metadata check slowed a transposed CPU row maximum by 2.38×. A local exception for direct reductions restored that case to within 1% of the original time and passed 45 CPU and 45 M2 controls. A further variant used PyTorch’s reduction tag and passed 69 checks per backend. It still needs broader operator coverage. A separate plain as_strided control failed in a cached Metal sequence on both stock and patched runs.</p>
<p><a href="inverse-check/README.txt">Reproduction and scope</a> · <a href="inverse-check/prior-art.txt">Prior work</a> · <a href="inverse-check/read-fix-device-tests.patch">Read fix with CPU and GPU tests</a> · <a href="inverse-check/performance/README.txt">Performance cost</a> · <a href="inverse-check/02-preserve-output.patch">Output fix</a></p>
<h2>A separate correctness finding in official PyTorch</h2>
<p>For two successive legal shapes, <code>x.reshape(y.shape) + y</code> produced 44 wrong values out of 120 on the second call on CPU and Metal with gradients enabled. Five guards were false, but a combined expression containing an ungrouped <code>or</code> evaluated true. Parenthesizing each predicate rejected the invalid cache entry and restored all 120 values on both devices. The same 44-element mismatch also reproduced on the stable 2.15.0 release. This is an end-to-end reproduction of <a href="https://github.com/pytorch/pytorch/issues/207098">#207098</a>. The fix was already proposed in the public discussion. Our patch and tests are local.</p>
<p><a href="reshape-investigation/upstream-dec10/regression.py">Standalone example</a> · <a href="reshape-investigation/upstream-dec10/diagnostic.txt">Cache diagnosis</a> · <a href="guard-fix/group-guard-predicates.patch">Patch and regression test</a> · <a href="guard-fix/verification.txt">Validation</a></p>
<h2>Cost of changing shapes</h2>
<img src="figures/guard-order.png" style="max-width:100%" alt="In a reused M2 graph the original guard stays fixed when the larger table switches position."><p>On the statistics workload, the input rows started with equal widths of 512, changed to 512 and 520, then matched again. The team compiled a second graph when widths first differed. The baseline reused one graph. The first mismatch in the primary runs took 541–628 ms on the A40, 295–299 ms on Blackwell and 144–167 ms on Metal with the team version. The return to equal widths reused the compiled graph. Warm timings below measure matching widths, so a short mixed workload can be slower overall.</p>
<p>The two product cases exchange the order of a 1024 × 257 table and a 23 × 48 table. Both compiled two graphs on the team revision and one on the baseline. All four combinations of width equality passed. The opt-in linear case compares the original batching pass with the team’s guarded batching enabled.</p>''')
for device,title in [('blackwell','NVIDIA RTX PRO 6000 Blackwell · Great Lakes'),('a40','NVIDIA A40 · Great Lakes'),('mps','Apple M2 · Metal')]:
    for dynamic in ['True','False']:
        page.append('<h2>'+title+' · '+('dynamic' if dynamic=='True' else 'static')+'</h2>')
        data=[]
        for r in rows:
            if r['device']!=device or r['dynamic']!=dynamic: continue
            ratio = float(r['speedup'] or 0)
            css = 'good' if ratio>1.05 else 'bad' if ratio<.95 else ''
            speed = f'<b class="{css}">{ratio:.2f}×</b>' if ratio else 'Grad fail'
            def pair(field):
                return ' → '.join(r[key+'_'+field].split('/')[0] for key in ['base','team'])
            data.append([r['workload'],round(float(r['base_median_us']),1),round(float(r['team_median_us']),1),speed,
                        ' / '.join([r['run1'],r['run2']]) if ratio else '—',pair('kernels') if device=='mps' else '—',pair('first_s')])
        table(['Workload','Base µs','Team µs','Base / team','Pass 1 / 2 ratios','Kernels','First call (s)'],data)
page.append('''<h2>Numerical checks</h2><p>Counts below are gradient elements outside tolerance against eager PyTorch. Each XSA case checks 4,718,592 input-gradient elements. Matching counts alone cannot establish elementwise equivalence between revisions. Both absolute and relative tolerances were 0.02 for BF16 and 0.0002 for FP32.</p>''')
table(['BF16 XSA','Device','Shapes','Base failures','Team failures'],[[r['workload'],r['device'],'dynamic' if r['dynamic']=='True' else 'static',r['base_gradient_failures'],r['team_gradient_failures']] for r in rows if not r['speedup']])
bf = list(csv.DictReader(open("bf16/summary.csv")))
page.append("<h2>Direct BF16 comparison</h2><p>For each dynamic XSA variant we used three seeds, identical inputs and gradient weights across revisions, and SHA-256 hashes of each contiguous output and input gradient. The FP32 reference uses the same BF16-rounded inputs cast to FP32. <a href='bf16/summary.csv'>Error counts by seed</a></p>")
bf_rows = []
for device in sorted({r['device'] for r in bf}):
    group = [r for r in bf if r['device'] == device]
    bf_rows.append([device,len(group),sum(r['identical_outputs']=='True' for r in group),sum(r['identical_gradients']=='True' for r in group)])
table(["Device","Comparisons","Identical outputs","Identical gradients"],bf_rows)
page.append('''<h2>How to read the measurements</h2>
<p>Each device ran 23 cases in dynamic and static modes with two compiler revisions and two process orders, for 184 records per GPU. We used the same native runtime within each device and switched the complete set of 11 changed Python compiler files via an import hook. CUDA used a team source build with CUDA 12.8 and pinned Triton 3.9.0+gitb7ddcf86. Metal used the November 15 nightly native build 7cf0bf7e. Absolute times depend on hardware and runtime.</p>
<p>Each main row pools 22 timed blocks across two fresh processes per revision, reversing revision order on the second pass. Each block includes 12 calls with synchronization around the block after six warmups. Times include host dispatch. XSA and GroupNorm include forward and backward. Other cases measure forward execution. First-call seconds include compilation and execution. Code and library caches can warm across cases. CUDA wrappers load some kernels externally. The source-text counts for CUDA are unreliable and omitted here. Kernel counts describe generated Metal definitions for the first shape, with forward and backward listed separately. External library calls are outside this count.</p>
<p>Ratios above 1 favor the team. Shading highlights changes over 5% in either direction as a reading aid. Run-to-run variation, especially on Metal, limits precision. These are selected workloads and synthetic controls. They do not establish model-wide throughput. Full sample blocks, numerical errors and graph transitions are in the JSONL files. The CSV includes quartiles and graph counts.</p></html>''')
Path('results.html').write_text('\n'.join(page))
