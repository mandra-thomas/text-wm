"""Generate the figures and the seven-checkpoint table from archived numerical outputs."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = {"gemma4-31b-it":"Gemma-4-31B","qwen3.8-27b":"Qwen3.8-27B","qwen3.5-9b":"Qwen3.5-9B",
          "qwen3-8b":"Qwen3-8B","llama3.1-8b":"Llama-3.1-8B","mistral-7b-v0.3":"Mistral-7B","olmo2-7b-instruct":"OLMo-2-7B"}
ARMS = dict(goal=("Objective","#9f4619","o"), card=("Quoted card","#6c5391","s"), label=("Box label","#137877","D"))
META = {"Creator":"Matplotlib","CreationDate":None,"ModDate":None}
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def main(source, fitted, out):
    data = [r for r in rows(source) if r["hist"] == "H0" and r["direction"] == "S" and r["level"] not in ("m","v")]
    cv = {(r["model"],r["arm"],r["level"],r["rule"]):r for r in rows(fitted)}
    out.mkdir(parents=True,exist_ok=True)
    focal = list(MODELS)[:2]
    fig, axes = plt.subplots(1,2,figsize=(6.7,1.95),layout="constrained")
    ticks = [-2,-1,0,1,2]
    for ax,m in zip(axes,focal):
        ax.axhline(0,color=".78",lw=.7)
        ax.plot(ticks,2*np.log(np.array([1/9,1/3,1,3,9])),color=".28",linestyle="--",label="Exact",lw=1.1)
        for a,(label,color,marker) in ARMS.items():
            points = sorted((int(r["level"]),float(r["delta"])) for r in data if r["model"]==m and r["arm"]==a)
            ax.plot(*zip(*points),marker=marker,color=color,label=label,markersize=3.6,lw=1.25)
        ax.set_title(MODELS[m],fontsize=10)
        ax.set_xticks(ticks,["10","25","50","75","90"])
        ax.set_xlabel("Target named when present (%)")
    axes[0].set_ylabel("Naming gap (nats)")
    axes[0].legend(loc="upper left",ncol=2,fontsize=7,frameon=False,columnspacing=.6,handlelength=1.4)
    fig.savefig(out/"presentation_curves.pdf",metadata=META)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(6.7,1.95),layout="constrained",sharey=True)
    for ax,m in zip(axes,focal):
        ax.axhline(.5,color=".4",ls=":",lw=1)
        for i,(a,(lbl,color,marker)) in enumerate(ARMS.items()):
            for xoffset,tag,filled in [(-.11,"zero",False),(.11,"fit_up",True)]:
                row = cv[m,a,"-2",tag]
                value,low,high = [float(row[k]) for k in ("value","lo","hi")]
                ax.errorbar(i+xoffset,value,yerr=[[max(0,value-low)],[max(0,high-value)]],marker=marker,
                            color=color,markerfacecolor=color if filled else "white",capsize=2,ms=5,
                            linewidth=1.2,linestyle="none",zorder=3)
        ax.set_xticks(range(3),[v[0] for v in ARMS.values()])
        ax.set_xlim(-.5,2.5)
        ax.set_ylim(.28,.715)
        ax.set_yticks([.3,.4,.5,.6,.7])
        ax.set_title(MODELS[m],fontsize=10)
    axes[0].set_ylabel("Reversed payoff")
    fig.savefig(out/"presentation_payoff.pdf",metadata=META)
    plt.close(fig)
    indexed={(r["model"],r["arm"]):r for r in data if r["level"]=="-2"}
    lines=[]
    for m,name in MODELS.items():
        cells=[]
        for a in ARMS:
            r=indexed[m,a]
            cells += [r["correct"], f'{float(r["zero"]):.3f}', f'{float(r["up"]):.3f}']
        lines.append(" & ".join([name]+cells)+r" \\")
    (out/"presentation_rows.tex").write_text("\n".join(lines)+"\n")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("values","absolute","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    main(a.values,a.absolute,a.output)
