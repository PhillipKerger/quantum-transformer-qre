"""Figures from released CSVs. Matplotlib and NumPy only."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from design import BASE, RADII, RESULTS, SHAPES


NAVY,TEAL,RED,GOLD,MUTED = "#203951","#007d74","#bf4c34","#986109","#65768b"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#b4c2c9","axes.labelcolor":NAVY,"text.color":NAVY,
                     "axes.titlecolor":NAVY,"axes.titleweight":"bold","axes.titlepad":10,
                     "axes.labelpad":6,"xtick.color":NAVY,"ytick.color":NAVY,
                     "legend.frameon":False,"legend.fontsize":9,"axes.axisbelow":True})


def read(folder,name,**where):
    with (folder/(name+".csv")).open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in where.items())]


def values(rows,key):
    return np.array([float(r[key]) for r in rows])


def band(ax,x,rows,key,label,color,marker="o"):
    y = values(rows,key)
    lo,hi = [values(rows,key+s) for s in ("_min","_max")]
    ax.vlines(x,lo,hi,lw=2.8,color=color,alpha=.4)
    ax.plot(x,y,color=color,marker=marker,markersize=5,mfc="white",mew=1.5,label=label)


def percent(ax):
    ax.set_ylim(-.03,1.055)
    ax.set_yticks(np.linspace(0,1,5))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))


def frame(labels):
    fig,axes = plt.subplots(1,len(labels),figsize=(5.4*len(labels),4.15),layout="constrained")
    for ax,title in zip(axes,labels,strict=True):
        ax.set_title(title,loc="left")
        ax.grid(axis="y",color="#e1e7ea",lw=.8)
    return fig,axes


def save(fig,path):
    fig.savefig(path,dpi=180,bbox_inches="tight")
    with plt.rc_context({"pdf.fonttype":42}):
        fig.savefig(path.with_suffix(".pdf"),bbox_inches="tight",metadata={"CreationDate":None})
    plt.close(fig)


def retrieval(folder,out):
    fig,(ax,bx) = frame(["A    Recall at 256 tokens","B    Perturbing the retrieval signal"])
    for u in [ax,bx]:
        u.axhline(1/16,color=MUTED,linestyle=":",lw=1.3)
        percent(u)
    ax.axvspan(-.5,3,color="#e7f5f2")
    ax.axvline(3,color=TEAL,lw=.75)
    x = np.arange(9)
    for task,label,color,mark in [("aligned","Aligned",TEAL,"o"),("paired","Paired",NAVY,"s")]:
        data = read(folder,"summary",task=task,group="radius",n=256,inference="exact")
        rows = sorted(data,key=lambda r:RADII[r["rule"]])
        band(ax,x,rows,"accuracy",label,color,mark)
    ax.set_xticks(x,["⅛","¼","½","1","2","4","8","16","32"])
    ax.set_xlim(-.3,8.3)
    ax.set_xlabel("Score-row radius  ·  shaded region ≤ 1")
    ax.set_ylabel("Accuracy")
    ax.legend(loc="upper left")
    for rule,color,mark in [("standard",NAVY,"s"),("SSgain",TEAL,"o"),
                            ("FFgain",RED,"^"),("SSdiff",GOLD,"D")]:
        rows = read(folder,"perturbations",task="aligned",rule=rule,amp=True)
        band(bx,values(rows,"noise"),rows,"accuracy",rule,color,mark)
    bx.set_xscale("log")
    bx.set_xticks([1e-10,1e-8,1e-6,1e-4,1e-2])
    bx.set_xlabel("Pre-gain noise SD / value RMS  ·  aligned recall")
    bx.minorticks_off()
    bx.legend(loc="center left",bbox_to_anchor=(0,.65),ncol=2)
    save(fig,out/"retrieval.png")


def construction(out):
    fig,(ax,bx) = frame(["A    Balanced construction","B    Recovery after rounding or noise"])
    rows = read(out,"witness")
    n = values(rows,"tokens")
    for a in (ax,bx):
        a.set_xscale("log",base=2)
        a.set_xticks(n,[f"{int(t):,}" for t in n],rotation=24)
        a.set_xlabel("Visible tokens, including the query")
    ax.plot(n,values(rows,"margin"),"o-",color=TEAL,label="Class margin")
    ax.plot(n,values(rows,"score"),"s-",color=NAVY,label="Matching score")
    ax.set_yscale("log")
    ax.legend()
    bx.axhline(1/16,color=MUTED,linestyle=":",lw=1.3)
    for field,label,style,color in [("dense_fp32","Direct FP32","s-",NAVY),
                                    ("stable_fp32","Centered FP32","o--",TEAL),
                                    ("noise_1e-06","Exact + noise, SD 10⁻⁶","^-",RED)]:
        bx.plot(n,values(rows,field),style,mfc="white",color=color,label=label)
    percent(bx)
    bx.set_ylabel("Accuracy")
    bx.legend(loc="lower left",bbox_to_anchor=(0,.10))
    save(fig,out/"witness.png")


def boundary(folder,out):
    fig,(ax,bx) = frame(["A    Loss above standard attention","B    Prediction changes on frozen weights"])
    order = ["FF","SS","SSgain","R1","R4","R8","R16"]
    rows = read(folder,"paired",shape=BASE,reference="standard")
    swaps = read(folder,"swaps",shape=BASE,metric="tv")
    def interval(a,records,dy,color,label):
        data = {r["rule"]: r for r in records}
        selected = [data[k] for k in order]
        x = values(selected,"estimate")
        err = np.array([x-values(selected,"lo"),values(selected,"hi")-x])
        a.errorbar(x,np.arange(len(x))+dy,xerr=err,fmt="o",color=color,label=label,
                   capsize=3,markersize=5,lw=1.3)
    for a in (ax,bx):
        a.set_yticks(np.arange(len(order)),order)
        a.set_ylim(len(order)-.4,-.6)
        a.axhspan(1.58,2.42,color="#e5f4f0",zorder=-1)
    interval(ax,rows,0,NAVY,None)
    ax.set_xlim(0,.75)
    ax.set_xlabel("Nats per test token")
    for rule,dy,color,label in [("mean",-.12,RED,"Mean"),("taylor",.12,TEAL,"Taylor")]:
        interval(bx,[r for r in swaps if r["inference"]==rule],dy,color,label)
    bx.set_xscale("log")
    bx.set_xlim(1e-5,1.)
    bx.legend(loc="lower left")
    bx.set_xlabel("Predictive total variation")
    save(fig,out/"boundary.png")


def language(folder,out):
    fig,(ax,bx) = frame(["A    Trained test loss","B    Frozen attention substitutions"])
    work = [("FF",TEAL,"o"),("R1",RED,"D"),("standard",NAVY,"s")]
    labels = list(SHAPES)
    keys = sorted(labels,key=lambda q:SHAPES[q][1]**2*SHAPES[q][0])
    ticks = [f"{SHAPES[q][0]} × {SHAPES[q][1]}" for q in keys]
    x = np.arange(len(keys))
    for rule,color,mark in work:
        rows = read(folder,"summary",task="lm",rule=rule,inference="exact")
        rows.sort(key=lambda r:keys.index(r["shape"]))
        band(ax,x,rows,"nll",rule,color,mark)
    for i,kind in enumerate(("mean","taylor")):
        for j,rule in enumerate(("FF","R1")):
            rows = read(folder,"summary",task="lm",rule=rule,inference=kind)
            rows.sort(key=lambda r:keys.index(r["shape"]))
            color = work[j][1]
            marker = work[j][2]
            bx.plot(x,values(rows,"tv"),marker=marker,ls="--" if i==0 else "-",color=color,
                    mfc="white" if i==0 else color,label=f"{rule} → {kind.title()}")
    for a in (ax,bx):
        a.set_xticks(x,ticks,rotation=16)
        a.set_xlabel("Layers × width  ·  fixed training targets")
    ax.set_ylabel("Nats per token")
    bx.set_ylabel("Predictive total variation")
    bx.set_yscale("log")
    ax.legend()
    bx.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1.1))
    save(fig,out/"scale.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=RESULTS)
    p.add_argument("--only",choices=("witness","retrieval","boundary","language"))
    args = p.parse_args()
    if args.only in (None,"witness"):
        construction(RESULTS)
    if args.only in (None,"retrieval"):
        retrieval(args.tables,RESULTS)
    if args.only in (None,"boundary"):
        boundary(args.tables,RESULTS)
    if args.only in (None,"language"):
        language(args.tables,RESULTS)


if __name__=="__main__":
    main()
