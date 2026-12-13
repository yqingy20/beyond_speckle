"""Paper-width E4 figures rendered solely from locked analysis sources."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def run():
    root=Path('results_e4');analysis=root/'analysis';out=root/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':7,'axes.titlesize':8,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'savefig.dpi':220})
    effects=pd.read_csv(analysis/'paired_intervals.csv').query("subset=='all'")
    effects=effects[effects.comparison.isin(['E1-E0','E2-E0','E3-E0','E4-E0'])]
    effects.to_csv(out/'forest_source.csv',index=False)
    colors={'E1':'#138079','E2':'#bc6531','E3':'#72539a','E4':'#176cb0'}
    fig,axes=plt.subplots(1,2,figsize=(7,2.7),layout='constrained',sharey=True)
    for ax,split,label in zip(axes,['val','test'],['Validation','Test']):
        data=effects[effects.split==split].set_index('comparison')
        for i,arm in enumerate(colors):
            row=data.loc[f'{arm}-E0'];ax.plot([row.two_way_lower,row.two_way_upper],[i,i],color=colors[arm],lw=2)
            ax.scatter(row['mean'],i,color=colors[arm],s=20)
        ax.axvline(0,color='.5',lw=.8,ls=':');ax.set(yticks=range(4),yticklabels=[f'{a}−E0' for a in colors],xlabel='Paired Dice difference',title=label)
        ax.grid(axis='x',alpha=.12)
    axes[0].invert_yaxis()
    fig.suptitle('Two-way image × paired-seed bootstrap 95% CI; n=5 seeds',fontsize=9)
    fig.savefig(out/'forest.pdf',bbox_inches='tight');plt.close(fig)
    history=pd.read_csv(analysis/'learning_history.csv');history.to_csv(out/'learning_e4_source.csv',index=False)
    palette=plt.get_cmap('tab10').colors
    fig,ax=plt.subplots(figsize=(7,3.3),layout='constrained')
    for (arm,seed),part in history.groupby(['arm','seed']):
        ax.plot(part.epoch,part.val_dice,color=palette[seed],ls='-' if arm=='E4' else '--',lw=1.1,alpha=.9)
        best=part[part.retained.astype(str).str.lower().eq('true')]
        ax.scatter(best.epoch,best.val_dice,color=palette[seed],marker='*',s=24)
    handles=[Line2D([],[],color=palette[s],label=f'Seed{s}') for s in range(5)]
    handles += [Line2D([],[],color='.3',ls='--',label='E0'),Line2D([],[],color='.3',ls='-',label='E4')]
    fig.legend(handles=handles,loc='outside lower center',ncol=7,frameon=False)
    ax.set(xlabel='Epoch',ylabel='Validation Dice',ylim=(0,1),title='E4 and frozen E0 learning curves; stars mark retained checkpoints')
    ax.grid(alpha=.15);fig.savefig(out/'learning_e4.pdf',bbox_inches='tight');plt.close(fig)
    arrays=np.load(analysis/'frontend_visual_arrays.npz',allow_pickle=False)
    original,residual,kernels=arrays['original'],arrays['residual'],arrays['kernels']
    maximum=max(float(np.max(np.abs(residual))),1e-8)
    transformed=original[:,None]+residual;gray_low=min(0.,float(transformed.min()));gray_high=max(1.,float(transformed.max()))
    ratios=pd.read_csv(analysis/'frontend_residual_ratios.csv');ratios.to_csv(out/'learned_front_source.csv',index=False)
    visual_rows=[]
    with PdfPages(out/'learned_front.pdf') as pdf:
        for example in range(3):
            fig=plt.figure(figsize=(7,4.8),layout='constrained');grid=fig.add_gridspec(3,6,width_ratios=[1,1,1,1,1,.075])
            for row,label in enumerate(['Original input','Residual front(x)','Transformed input']):
                for seed in range(5):
                    ax=fig.add_subplot(grid[row,seed]);data=original[example] if row==0 else residual[example,seed] if row==1 else transformed[example,seed]
                    im=ax.imshow(data,cmap='coolwarm' if row==1 else 'gray',vmin=-maximum if row==1 else gray_low,vmax=maximum if row==1 else gray_high)
                    ax.set_xticks([]);ax.set_yticks([])
                    for spine in ax.spines.values():spine.set_visible(False)
                    if row==0:ax.set_title(f'Seed{seed}',fontsize=7)
                    if seed==0:ax.set_ylabel(label,fontsize=7)
                    if row==1:residual_image=im
                    visual_rows.append(dict(page=example+1,image_id=str(arrays['image_id'][example]),stratum=str(arrays['stratum'][example]),seed=seed,
                                            panel=label,npz='analysis/frontend_visual_arrays.npz',minimum=float(data.min()),maximum=float(data.max()),
                                            color_min=-maximum if row==1 else gray_low,color_max=maximum if row==1 else gray_high))
            fig.colorbar(residual_image,cax=fig.add_subplot(grid[1,5]),label='Residual')
            fig.suptitle(f"Frozen {arrays['stratum'][example]} train example: {arrays['image_id'][example]}",fontsize=9)
            fig.supxlabel(f'Gray range shared across inputs [{gray_low:.3f}, {gray_high:.3f}]; residual scale shared across all 15 transformations',fontsize=6)
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        fig=plt.figure(figsize=(7,5.8),layout='constrained');grid=fig.add_gridspec(5,6,height_ratios=[1.6,1,1,1,1],width_ratios=[1,1,1,1,1,.07])
        ax=fig.add_subplot(grid[0,:5]);ax.boxplot([ratios[ratios.seed==s].residual_L2_ratio.dropna() for s in range(5)],tick_labels=[f's{s}' for s in range(5)],flierprops={'markersize':2})
        ax.set(ylabel='Valid-region L2 residual / input',title='Residual intensity over all 615 images per seed');ax.grid(axis='y',alpha=.15)
        limit=max(float(np.max(np.abs(kernels))),1e-8)
        for channel in range(4):
            for seed in range(5):
                ax=fig.add_subplot(grid[channel+1,seed]);im=ax.imshow(kernels[seed,channel],cmap='coolwarm',vmin=-limit,vmax=limit,interpolation='nearest')
                ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f's{seed}, filter{channel}',fontsize=6)
        fig.colorbar(im,cax=fig.add_subplot(grid[1:,5]),label='First-convolution weight')
        fig.suptitle('Frontend residual distribution and all four learned 3×3 kernels',fontsize=9)
        pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(visual_rows).to_csv(out/'frontend_visual_source.csv',index=False)
    pd.read_csv(analysis/'frontend_kernels.csv').to_csv(out/'frontend_kernel_source.csv',index=False)
    (out/'FIGURE_SOURCES.md').write_text('''# E4 figure sources

All figures use a 7-inch double-column design with embedded TrueType fonts.

| PDF | Source CSV | Method |
| --- | --- | --- |
| forest.pdf | forest_source.csv | Validation/test, four contrasts vs E0, primary two-way percentile 95% intervals. E4-E0 primary; legacy contrasts harmonized references. |
| learning_e4.pdf | learning_e4_source.csv | All five E0/E4 validation histories; same seed color, E0 dashed/E4 solid; retained epochs starred. |
| learned_front.pdf | learned_front_source.csv, frontend_visual_source.csv, frontend_kernel_source.csv | Pages 1–3: fixed low/medium/high representative train images, all five seeds; shared residual/gray bounds. Page 4: all 615 ratio distributions/seed and 20 first-layer kernels. Arrays in analysis/frontend_visual_arrays.npz. |
''',encoding='utf-8')


if __name__=='__main__':run()
