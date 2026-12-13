"""Publication-size plots from the recorded samples. Run from the evaluation directory."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "axes.spines.bottom":False, "text.color":"#163345",
                     "xtick.color":"#29485b", "ytick.color":"#29485b","axes.labelcolor":"#29485b",
                     "pdf.fonttype":42,"font.family":"DejaVu Sans"})
folder = Path("figures")
folder.mkdir(exist_ok=True)
def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(folder/(name+"."+ext),dpi=190,facecolor="white",bbox_inches="tight",pad_inches=.22)
    plt.close(fig)

rows = list(csv.DictReader(open("all-gpus.csv")))
data = {(r["workload"],r["device"]):r for r in rows if r["dynamic"]=="True"}
cases = []
for case, name in [("softmax_split","Softmax"),("rmsnorm_split","RMSNorm"),("layernorm_split","LayerNorm")]:
    for scale in ["small","medium","large"]:
        cases.append((case+"-"+scale,name+" · "+scale))
cases += [("amax-256","Row max · equal"),("amax-192","Row max · unequal"),
          ("stats-mixed","Row statistics"),("products-0","Product · large first"),
          ("products-1","Product · large second"),("linear-opt-in","Linear batching (opt-in)"),
          ("groupnorm-silu","GroupNorm + SiLU"),("xsa_unsqueeze-fp32","XSA · unsqueeze"),
          ("xsa_expand-fp32","XSA · expand"),("broadcast-scan","Broadcast scan"),
          ("reshape","Reshape · 2-D to 4-D"),("control","No-split control")]
devices = ["mps","a40","blackwell"]
z = np.array([[float(data[k,d]["speedup"]) for d in devices] for k,_ in cases])
balanced = {r["name"]:r["quartiles"][1] for r in map(json.loads,open("balanced-metal.jsonl")) if r["dynamic"]}
z[:,0] = [balanced[k] for k,_ in cases]
fig,ax = plt.subplots(figsize=(7.4,8.9))
fig.subplots_adjust(left=.33,right=.98,top=.86,bottom=.105)
ax.imshow(np.log2(z),cmap=LinearSegmentedColormap.from_list("ratio",["#bd522e","#f1f5f4","#006462"]),
          norm=TwoSlopeNorm(vcenter=0,vmin=-1,vmax=1),aspect="auto")
ax.set_yticks(range(len(cases)),[n for _,n in cases])
ax.set_xticks(range(3),["Apple M2","A40","RTX PRO 6000"])
ax.xaxis.tick_top()
ax.tick_params(length=0,pad=8)
for r, (case,_) in enumerate(cases):
    for j,dev in enumerate(devices):
        x=z[r,j]
        ax.text(j,r,f"{x:.2f}×",ha="center",va="center",weight="bold",color="white" if x>=1.58 or x<.61 else "#132e3f")
for y in [2.5,5.5,8.5,14.5,17.5,19.5]:
    ax.axhline(y,c="white",lw=2)
fig.text(.015,.968,"Dynamic-shape speedup by workload",fontsize=17,weight="bold")
fig.text(.015,.929,"Original time ÷ team time on each GPU. Teal means faster, orange means slower.",fontsize=10)
fig.text(.015,.042,"M2: 12 paired blocks. NVIDIA: 22 blocks per revision. Color saturates at 0.5× and 2×.\nFP32. XSA and GroupNorm include backward. Follow-up measurements appear in the report.",fontsize=9)
save(fig,"workloads")

fig,axes=plt.subplots(1,2,figsize=(10,4.5))
fig.subplots_adjust(left=.10,right=.98,top=.77,bottom=.22,wspace=.32)
fig.text(.03,.93,"A reused graph keeps its original width check",weight="bold",fontsize=16)
fig.text(.03,.85,"Apple M2 · Two independent reductions exchange sizes. Both pairs keep equal widths.")
for ax,init in zip(axes,["first","second"]):
    for idx,mode in enumerate(["off","on"]):
        x=json.loads(Path(f"streams/mps-{init}-{mode}.json").read_text())
        vals=[x["median"][k] for k in ["first","second"]]
        bars=ax.bar(np.arange(2)+(.18 if idx else -.18),vals,width=.33,color=["#8b9eab","#007772"][idx],
                    label=["Disabled","Enabled"][idx])
        ax.bar_label(bars,fmt="%.0f",padding=3)
    ax.set_title(f"Initially larger: {init} table",fontsize=11,loc="left",weight="bold")
    ax.set_ylim(0,200)
    ax.set_xticks([0,1],["First larger","Second larger"])
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.22)
    ax.tick_params(length=0)
axes[0].set_ylabel("Warm µs per call")
axes[0].legend(ncols=2,loc="upper left",bbox_to_anchor=(-.12,-.15),frameon=False)
fig.text(.48,.046,"One graph per run · median of 24 blocks of 48 calls",fontsize=9)
save(fig,"guard-order")

dims = list(map(json.loads,open("dimensions/sweep.jsonl")))
fig,axes=plt.subplots(1,3,figsize=(10,4.3),sharey=True)
fig.subplots_adjust(left=.085,right=.99,top=.73,bottom=.23,wspace=.12)
fig.text(.035,.92,"The split-head benefit depends on which dimension varies",fontsize=15,weight="bold")
fig.text(.035,.83,"Apple M2 · Identical timed input (2 × 512 × 512) · Each bar is the median of 16 paired ratios.")
for ax,op in zip(axes,["softmax_split","layernorm_split","rmsnorm_split"]):
    group=[r for r in dims if r["base"]["fn"]==op]
    low,med,high=np.array([r["quartiles"] for r in group]).T
    ax.set_title({"softmax_split":"Softmax","layernorm_split":"LayerNorm","rmsnorm_split":"RMSNorm"}[op],loc="left",weight="bold",fontsize=11)
    bars=ax.bar(range(4),med,width=.72,color=["#8b9eab","#8b9eab","#007772","#007772"],
                yerr=[med-low,high-med],error_kw=dict(ecolor="#213748",capsize=3))
    for j,val in enumerate(med):
        ax.text(j,high[j]+.2,f"{val:.2f}",ha="center",fontsize=9)
    ax.set_ylim(0,9)
    ax.set_xticks(range(4),["Fixed","Length","Width","Both"],fontsize=9)
    ax.axhline(1,color="#233b4d",ls="--",lw=.8)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.22)
    ax.tick_params(length=0,pad=5)
axes[0].set_ylabel("Baseline / team runtime (×)")
fig.text(.036,.056,"Whiskers show the middle 50% of ratios. For the two right-hand bars in each panel, kernels fell from two to one.",fontsize=9)
save(fig,"dynamic-dimensions")
