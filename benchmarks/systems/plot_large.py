"""Plot the measured cold/primed trials and sidecar-placement crossover."""
import argparse
import csv
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


PHASES = [("cold_verified", "Cold", "#1b5b88"), ("primed_partly_resident", "Primed", "#b95520")]
ARMS = [("qwen-envoy", "Qwen · greedy"), ("qwen-spec-envoy", "Qwen · draft"),
        ("deepseek-envoy", "DeepSeek · greedy")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.trials.open() as f:
        rows = list(csv.DictReader(f))
    rates = {(r["arm"], r["cache"], int(r["pair"])):float(r["decode_tps"]) for r in rows}
    fig, (ax, delta) = plt.subplots(1, 2, figsize=(12.7, 5.3), gridspec_kw={"width_ratios":[1.35,1]})
    fig.subplots_adjust(left=.073, right=.97, bottom=.25, top=.78, wspace=.30)
    fig.suptitle("SSD-streamed decode on the 36 GiB M4 Max", x=.073, ha="left",
                 fontsize=19, weight="bold")
    fig.text(.073,.87,"One request at a time. Qwen generated 48 tokens and DeepSeek generated 24. Three trials per condition.",
             fontsize=11, color="#384752")
    for a in (ax,delta):
        a.spines[["top","right"]].set_visible(False)
        a.tick_params(axis="both",length=0,pad=5)
        a.grid(axis="y",color="#e2e6e8",lw=.8)
        a.set_axisbelow(True)
    ax.set_title("External SSD · larger values are faster",loc="left",pad=12,fontsize=12,weight="bold")
    last=0
    for i,(arm,_) in enumerate(ARMS):
        for j,(phase,_,color) in enumerate(PHASES):
            x=i+(j-.5)*.30
            vals=[v for (a,b,_),v in rates.items() if a==arm and b==phase]
            if not vals:
                continue
            last=max(last,max(vals))
            offsets=[(k-(len(vals)-1)/2)*.04 for k in range(len(vals))]
            ax.scatter([x+d for d in offsets],vals,s=36,color=color,alpha=.75,zorder=3)
            med=statistics.median(vals)
            ax.plot([x-.092,x+.092],[med,med],color=color,lw=3,zorder=4)
    ax.set_ylim(0,max(1,last*1.18))
    ax.set_xticks(range(len(ARMS)),[label for _,label in ARMS],fontsize=9)
    ax.set_ylabel("Decode tokens/s")
    ax.legend(handles=[Line2D([0],[0],marker="o",ls="",color=c,label=n) for _,n,c in PHASES],
              frameon=False,loc="upper right",ncols=2,fontsize=9)
    delta.set_title("Move only the Qwen sidecar to internal SSD",loc="left",pad=12,fontsize=12,weight="bold")
    delta.axhline(0,ls="--",color="#53636b",lw=1.2)
    gains=[]
    for i,(phase,_,color) in enumerate(PHASES):
        left={k:v for (a,c,k),v in rates.items() if a=="qwen-split-external" and c==phase}
        right={k:v for (a,c,k),v in rates.items() if a=="qwen-split-internal" and c==phase}
        paired=[100*(right[k]/left[k]-1) for k in sorted(left.keys() & right.keys())]
        if not paired:
            continue
        gains.extend(paired)
        dx=[(k-(len(paired)-1)/2)*.09 for k in range(len(paired))]
        delta.scatter([i+d for d in dx],paired,s=39,color=color,alpha=.78,zorder=3)
        m=statistics.median(paired)
        delta.plot([i-.15,i+.15],[m,m],lw=3,color=color,zorder=4)
    lim=max(4,max(map(abs,gains),default=0)*1.24)
    delta.set_ylim(-lim,lim)
    delta.set_xlim(-.55,1.55)
    delta.set_xticks([0,1],["Cold","Primed"])
    delta.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}%"))
    delta.set_ylabel("Change in decode throughput\nPositive = internal sidecar faster")
    fig.text(.073,.12,"Each dot is one trial (left) or a within-block relative change (right). Horizontal bars mark medians.",
             fontsize=10,color="#34454f")
    fig.text(.073,.065,"Primed = fresh process after the same request. Shards stay external in both placements. On the right, 0% means a tie.",
             fontsize=9.5,color="#465b67")
    args.out.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.out,dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
