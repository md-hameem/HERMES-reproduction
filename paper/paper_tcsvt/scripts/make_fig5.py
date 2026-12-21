"""C1/C4 retrospective decomposition and G4 prospective component ablation.

Panel (a) contains every C1/C4 cell, including all 16 previously scattered
InternVL3 cells. Cells use ordinal x positions (zero measured-value jitter).
Panel (b) replaces the redundant scatter with the prospective G4 ablation.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from tcsvt_plot_style import (
    CHARCOAL, MUTED_GRAY, SAGE_TEAL, SLATE_GRAY, TERRACOTTA, SOFT_BLUE,
    setup_tcsvt_mpl, style_axes, hatch_bar,
)

TCSVT_DIR = Path(__file__).resolve().parents[1]
LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
PART3 = TCSVT_DIR / "part3_numbers_lock.json"
OUT_PDF = TCSVT_DIR / "figures/fig5_c1_c4_runtime_arch.pdf"


def build_fig5() -> Path:
    setup_tcsvt_mpl()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    part3 = json.loads(PART3.read_text(encoding="utf-8"))
    c1 = lock["c1_modern_runtime"]["post_hoc_457_lifecycle_diff"]["rows"]
    c4 = lock["c4_internvl"]["post_hoc_457_lifecycle_diff"]["rows"]
    cohorts = []
    for label, source, model in [("C1 OV-0.5B", c1, "0.5b"), ("C1 OV-7B", c1, "7b"),
                                  ("C4 IV3-1B", c4, "1b"), ("C4 IV3-8B", c4, "8b")]:
        rows = sorted((r for r in source if f"-{model}-" in r["cell"]),
                      key=lambda r:r["naive_raw_pred_mib"]-r["measured_peak_mib"])
        cohorts.append((label, rows))
    assert sum(len(r) for _,r in cohorts)==26
    fig=plt.figure(figsize=(7.16,2.90))
    a=fig.add_axes([.09,.25,.405,.51])
    b=fig.add_axes([.657,.25,.319,.51])

    a.axhline(0,color=SLATE_GRAY,ls="--",lw=.8)
    pos=0.
    ticks,labels=[],[]
    for label,rows in cohorts:
        start=pos
        for r in rows:
            raw=r["naive_raw_pred_mib"]-r["measured_peak_mib"]
            adj=r["adj_pred_mib"]-r["measured_peak_mib"]
            a.plot([pos,pos],[raw,adj],c=MUTED_GRAY,lw=.9,zorder=2)
            a.scatter(pos,raw,marker="s",s=26,facecolor="white",edgecolor=TERRACOTTA,lw=1.1,zorder=3)
            a.scatter(pos,adj,marker="o",s=16,c=SAGE_TEAL,edgecolor="white",lw=.35,zorder=4)
            pos+=1
        ticks.append((start+pos-1)/2)
        labels.append(label.replace(" ","\n",1)+f"\n({len(rows)})")
        pos+=.65
    a.set(xlim=(-.7,pos-.3),ylim=(-1000,5600),xticks=ticks,xticklabels=labels,
          yticks=[-1000,0,2000,4000],ylabel="Pred. − meas. (MiB)")
    for label in a.get_xticklabels():
        label.set_linespacing(1.25)
    style_axes(a)
    handles=[
        Line2D([0],[0],marker="s",ls="None",mfc="white",mec=TERRACOTTA,mew=1.2,ms=6,label="4.45 raw"),
        Line2D([0],[0],marker="o",ls="None",mfc=SAGE_TEAL,mec="white",mew=.4,ms=6,label="4.57.1 adjusted"),
    ]
    fig.text(.08,.975,"(a) C1/C4: all 26 signed errors",fontsize=10,weight="bold",va="top")
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.075,.905),ncol=2,
               frameon=False,handlelength=1.0,handletextpad=.35,columnspacing=.8,fontsize=9)

    metrics=part3["g4_modern_prospective"]["prospective"]["ablation_metrics"]["all"]
    variants=["legacy_445","rotary_only","vision_only","cast_only","cache_only","full_4571"]
    names=["Legacy","Rotary","Vision","Cast","Cache","Full"]
    med=[metrics[v]["cal"]["medae_mib"] for v in variants]
    acc=[100*metrics[v]["cal"]["accuracy"] for v in variants]
    levels=np.arange(6)
    bars=b.barh(levels,med,height=.64,color=[SOFT_BLUE]*5+[SAGE_TEAL],
                edgecolor=[SLATE_GRAY]*5+[CHARCOAL],linewidth=.75)
    for y,v in zip(levels,med,strict=True):
        b.text(v+19,y,f"{v:.2f}",ha="left",va="center",fontsize=9,color=CHARCOAL)
    b.set(yticks=levels,yticklabels=[f"{name} {pct:.1f}%" for name,pct in zip(names,acc,strict=True)],
          xlim=(0,1150),xticks=[0,400,800],xlabel="Cal. MedAE (MiB)")
    b.invert_yaxis()
    fig.text(.59,.975,"(b) G4 prospective (128/128)",fontsize=10,weight="bold",va="top")
    fig.text(.59,.90,"Stage accuracy beside each variant",fontsize=9,va="top")
    style_axes(b,grid_axis="none")
    hatch_bar(b,bars[4],spacing_pt=4.5,color=SLATE_GRAY)
    fig.savefig(OUT_PDF,bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__=="__main__":
    print(build_fig5())
