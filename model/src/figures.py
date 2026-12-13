"""Figures generated directly from the frozen manifest, logs, masks and paired scores."""
import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.data.preprocess import preprocess

ROOT = Path("results")
A = ROOT/"analysis"
PALETTE = dict(E0="#33465a", E1="#138079", E2="#bc6531", E3="#72539a", E4="#875c48")
FEATURE_LABEL = dict(contrast="Lesion contrast", speckle_proxy="Texture variation", boundary_sharpness="Boundary gradient")


def setup():
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#273a49","axes.titleweight":"semibold",
                         "figure.dpi":130, "savefig.dpi":160})
    cv2.setNumThreads(1)


def manifest():
    return pd.read_csv("data/manifest.csv")


def readim(path):
    return cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)


def contour(ax,mask,color):
    for curve in cv2.findContours((mask>0).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        pts = np.concatenate([curve[:,0],curve[:1,0]],axis=0)
        ax.plot(pts[:,0],pts[:,1],color=color,linewidth=1.1)


def show_scan(ax,im,title):
    ax.imshow(im,cmap="gray",vmin=0,vmax=255)
    ax.set_title(title,fontsize=9)
    ax.set_axis_off()


def examples():
    data = manifest().query("split=='train'")
    fig, axes = plt.subplots(1,2,figsize=(8,3.45),layout="constrained")
    for (label,items),ax in zip(data.groupby("class_label"),axes):
        r = items.iloc[0]
        show_scan(ax,readim(r.image_path),r.image_id+"   /   "+label)
        contour(ax,readim(r.mask_path),"#5fe5ce")
    return fig


def cohort():
    df = manifest()
    fig,axes=plt.subplots(1,2,figsize=(8,3.25),layout="constrained")
    counts = pd.crosstab(df.split,df.class_label).loc[["train","val","test"]]
    counts.plot.barh(stacked=True,ax=axes[0],color=["#157d76","#bacfd2"],width=.63)
    axes[0].set(ylabel="",xlabel="Images",title="Frozen split")
    axes[0].legend(frameon=False,fontsize=8)
    sizes = df.groupby("group_id").size().value_counts().sort_index()
    axes[1].bar(sizes.index,sizes.values,color="#38566a")
    axes[1].set(yscale="log",xlabel="Images in a content group",ylabel="Groups (log scale)",title="Related views")
    axes[1].set_xticks(sizes.index)
    return fig


def arm_panel():
    row=manifest().query("split=='train'").iloc[0]
    im=readim(row.image_path)
    fig,axes=plt.subplots(2,2,figsize=(7,5),layout="constrained")
    for ax,(arm,title) in zip(axes.flat,[("E0","Raw"),("E1","3 × 3 median"),("E2","CLAHE, clip 2"),("E3","Median then CLAHE")]):
        show_scan(ax,preprocess(im,arm),arm+"   /   "+title)
    return fig


def curves():
    selected=json.loads((ROOT/"selection.json").read_text())["selected"]
    fig,axes=plt.subplots(1,2,figsize=(8,3.2),layout="constrained")
    for r in selected:
        arm=r["config"]["arm"]
        h=pd.read_csv(ROOT/"runs"/r["run_id"]/"history.csv")
        for ax,col in zip(axes,["loss","val_dice"]):
            ax.plot(h.epoch,h[col],color=PALETTE[arm],alpha=.72,linewidth=1.2)
        axes[1].scatter(r["best_epoch"],r["best_val"],color=PALETTE[arm],s=13)
    axes[0].set(xlabel="Epoch",ylabel="BCE + soft Dice loss",title="Training objective")
    axes[1].set(xlabel="Epoch",ylabel="Mean native Dice",title="Validation checkpoints")
    axes[0].legend(handles=[Line2D([0],[0],color=v,label=k) for k,v in PALETTE.items() if k in {r["config"]["arm"] for r in selected}],frameon=False,fontsize=8)
    return fig


def seed_plot():
    df=pd.read_csv(A/"by_seed.csv")
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout="constrained")
    for ax,metric in zip(axes,["dice","iou"]):
        for seed,g in df.groupby("seed"):
            g=g.sort_values("arm")
            ax.plot(g.arm,g[metric],marker=["o","s","^"][seed],label=f"Seed {seed}",
                    color=["#335769","#148478","#a66136"][seed])
        ax.set(title="Test "+metric.upper(),ylabel="Image-mean score",xlabel="Input condition")
        ax.grid(axis="y",alpha=.25)
    axes[0].legend(frameon=False)
    return fig


def paired_plot():
    df=pd.read_csv(A/"paired_intervals.csv").query("subset=='all'")
    fig,ax=plt.subplots(figsize=(8,3.2),layout="constrained")
    for i,r in enumerate(df.itertuples()):
        ax.plot([r.lower,r.upper],[i,i],color=PALETTE[r.comparison[:2]],lw=3)
        ax.scatter(r.mean,i,c=PALETTE[r.comparison[:2]],s=38)
    ax.axvline(0,color="#67727e",linewidth=1,ls=":")
    ax.set(yticks=range(len(df)),yticklabels=df.comparison,xlabel="Paired change in Dice",title="Image-weighted differences with 95% group-bootstrap intervals")
    ax.invert_yaxis()
    return fig


def class_plot():
    df=pd.read_csv(A/"paired_intervals.csv")
    df=df[(df.subset!="all")&df.comparison.str.endswith("E0")]
    fig,ax=plt.subplots(figsize=(8,3),layout="constrained")
    for i,(name,frame) in enumerate(df.groupby("comparison")):
        for offset,r in zip([-.12,.12],frame.sort_values("subset").itertuples()):
            y=i+offset
            color="#146e69" if r.subset=="benign" else "#a85a34"
            ax.plot([r.lower,r.upper],[y,y],color=color,lw=2)
            ax.scatter(r.mean,y,color=color,marker="o" if offset<0 else "s")
    ax.axvline(0,color="#637381",ls=":",lw=1)
    ax.set(yticks=range(df.comparison.nunique()),yticklabels=sorted(df.comparison.unique()),xlabel="Paired change in Dice")
    ax.invert_yaxis()
    ax.legend(handles=[Line2D([],[],color=c,marker=m,label=l) for c,m,l in
                       [("#146e69","o","Benign"),("#a85a34","s","Malignant")]],frameon=False)
    return fig


def feature_plot():
    df=pd.read_csv(A/"feature_bins.csv")
    fig,axes=plt.subplots(1,3,figsize=(8.5,3.15),sharey=True,layout="constrained")
    for ax,(name,title) in zip(axes,FEATURE_LABEL.items()):
        for comparison,g in df[df.feature==name].groupby("comparison"):
            g=g.set_index("level").reindex(["low","medium","high"])
            ax.plot(["Low","Mid","High"],g["mean"],color=PALETTE[comparison[:2]],marker="o",label=comparison)
        ax.axhline(0,ls=":",c="gray",lw=1)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel("Training-set thirds")
    axes[0].set_ylabel("Mean paired Dice change")
    axes[0].legend(frameon=False,fontsize=7)
    return fig


def case_panel():
    deltas=pd.read_csv(A/"paired_images.csv").query("comparison=='E3-E0'").sort_values(["delta","image_id"])
    metrics=pd.read_csv(ROOT/"eval/per_image_metrics.csv").query("split=='test'")
    rows=manifest().set_index("image_id")
    fig,axes=plt.subplots(3,3,figsize=(8,6.25),layout="constrained")
    case_ids=[deltas.iloc[i].image_id for i in [-1,len(deltas)//2,0]]
    for axes_row,case in zip(axes,case_ids):
        pivot=metrics[metrics.image_id==case].pivot(index="seed",columns="arm",values="dice")
        diff=pivot.E3-pivot.E0
        seed=(diff-diff.mean()).abs().idxmin()
        row=rows.loc[case]
        image,truth=readim(row.image_path),readim(row.mask_path)
        ax=axes_row[0]
        show_scan(ax,image,case+"   /   annotation")
        contour(ax,truth,"#59e9d0")
        for ax,arm in zip(axes_row[1:],["E0","E3"]):
            record=metrics[(metrics.image_id==case)&(metrics.seed==seed)&(metrics.arm==arm)].iloc[0]
            show_scan(ax,image,f"{arm}   /   Dice {record.dice:.2f}   /   seed {seed}")
            contour(ax,truth,"#59e9d0")
            contour(ax,readim(record.pred_path),"#ff9b4b")
    return fig
