"""Compute and plot supplementary gain-invariant ratios for the frozen manifest."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.scale_invariant_v2 import METRICS,run_supplementary


def main():
    root=Path.cwd();frame,changes,summary=run_supplementary(root)
    out=root/'results/analysis_v2/supplementary_scale_invariant'
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
    colors=['#3274A1','#D78536','#608B72']
    for ax,name,title in zip(axes,METRICS,['Background patch CV','Boundary / background texture gradient']):
        part=summary[(summary.split=='all')&(summary.class_label=='all')&(summary.metric==name)].sort_values('arm')
        for y,row,color in zip(range(3),part.itertuples(),colors):
            ax.plot([row.relative_pct_q25,row.relative_pct_q75],[y,y],color=color,linewidth=7,solid_capstyle='round',alpha=.5)
            ax.plot(row.relative_pct_median,y,'o',color=color,markersize=9)
            ax.annotate(f'{row.relative_pct_median:+.1f}%',(row.relative_pct_median,y),xytext=(0,12),textcoords='offset points',ha='center',fontsize=11)
        ax.axvline(0,color='#555555',linestyle='--',linewidth=.8)
        ax.set(yticks=range(3),yticklabels=['E1 median','E2 CLAHE','E3 median + CLAHE'],ylim=(-.6,2.6),xlabel='Paired change vs E0 (%)',title=title)
        ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
    fig.suptitle('SUPPLEMENTARY · fixed E0 background regions · median and IQR',fontsize=15)
    fig.savefig(out/'supplementary_paired_changes.png',dpi=160,bbox_inches='tight');plt.close(fig)
    print(json.dumps({'status':'figure_created','arm_rows':len(frame),'paired_rows':len(changes)},indent=2))


if __name__=='__main__':main()
