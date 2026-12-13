"""Three 16:9 scientific PNG figures; reuse frozen statistics and train example."""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

from src.data.preprocess import ARMS,preprocess

BG='#FAFAF7';INK='#1E2D33';MUTED='#526269'
CLASS_COLORS={'benign':'#3274A1','malignant':'#D78536'}
ARM_COLORS={'E1':'#3274A1','E2':'#D78536','E3':'#608B72'}


def slide(title):
    fig=plt.figure(figsize=(16,9),facecolor=BG)
    fig.text(.06,.95,'FROZEN COHORT · 615 IMAGES',color='#276D65',fontsize=15,weight='bold',va='top')
    fig.text(.06,.885,title,color=INK,fontsize=27,weight='bold',va='top')
    return fig


def save(fig,out,name):
    # No tight bounding box: exact 16:9 dimensions are part of the deliverable.
    fig.savefig(out/name,dpi=120,facecolor=BG)
    plt.close(fig)


def primary_slide_table(shifts):
    rows=[]
    for arm,part in shifts.groupby('arm',sort=True):
        for feature in ('contrast','speckle_proxy','boundary_sharpness'):
            values=part[f'relative_pct_{feature}'].to_numpy(float)
            values=values[np.isfinite(values)]
            q25,median,q75=np.quantile(values,[.25,.5,.75])
            rows.append({'arm':arm,'feature':feature,'n_pairs':len(values),'q25_relative_pct':q25,
                         'median_relative_pct':median,'q75_relative_pct':q75,'population':'all retained images'})
    return pd.DataFrame(rows)


def build(root):
    root=Path(root).resolve();data=root/'results/analysis_v2';out=data/'slides_figures';out.mkdir(parents=True,exist_ok=True)
    try:font_manager.findfont('Avenir Next',fallback_to_default=False);font='Avenir Next'
    except ValueError:font='DejaVu Sans'
    plt.rcParams.update({'font.family':font,'font.size':16,'text.color':INK,'axes.labelcolor':INK,
                         'xtick.color':INK,'ytick.color':INK,'axes.facecolor':BG,'axes.titleweight':'bold'})
    counts=pd.read_csv(data/'split_class_counts.csv')
    exclusions=pd.read_csv(data/'excluded_images.csv')
    groups=pd.read_csv(data/'duplicate_group_sizes.csv')
    manifest=pd.read_csv(root/'data/manifest.csv')
    audit=pd.read_csv(root/'data/audit_log.csv')
    audit_numbers=pd.DataFrame([{'source_pairs':len(audit),'retained_images':len(manifest),
       'retained_content_groups':len(groups),'excluded_images':len(exclusions),'excluded_content_groups':exclusions.group_id.nunique(),
       'excluded_benign':int((exclusions.class_label=='benign').sum()),'excluded_malignant':int((exclusions.class_label=='malignant').sum())}])
    audit_numbers.to_csv(out/'data_audit_numbers.csv',index=False)
    a=audit_numbers.iloc[0]
    fig=slide('Content conflicts were excluded before splitting.')
    for x,value,label in [(.07,a.source_pairs,'Source image–mask pairs'),(.39,a.retained_images,'Retained images'),(.73,a.retained_content_groups,'Content groups')]:
        fig.text(x,.665,f'{value}',fontsize=70,weight='bold',color=INK)
        fig.text(x,.615,label,fontsize=19,color=MUTED)
    fig.add_artist(FancyArrowPatch((.265,.71),(.35,.71),transform=fig.transFigure,
                                  arrowstyle='-|>',mutation_scale=28,linewidth=2.5,color='#276D65'))
    fig.text(.07,.455,f'{a.excluded_images} excluded',fontsize=29,weight='bold')
    fig.text(.07,.393,f'{a.excluded_content_groups} groups with benign–malignant conflicts',fontsize=19)
    fig.text(.07,.342,f'{a.excluded_benign} benign + {a.excluded_malignant} malignant images',fontsize=18,color=MUTED)
    fig.text(.07,.24,'Raw files retained.\nContent groups are not verified patients.',fontsize=18,color=MUTED,linespacing=1.6)
    ax=fig.add_axes([.56,.19,.37,.31])
    for y,split in zip([2,1,0],['train','val','test']):
        b=int(counts[(counts.split==split)&(counts.class_label=='benign')].n_images.iloc[0])
        m=int(counts[(counts.split==split)&(counts.class_label=='malignant')].n_images.iloc[0])
        ax.barh(y,b,color=CLASS_COLORS['benign'],height=.55)
        ax.barh(y,m,left=b,color=CLASS_COLORS['malignant'],height=.55)
        for x,v in [(b/2,b),(b+m/2,m)]:ax.text(x,y,str(v),color='white',ha='center',va='center',fontsize=17,weight='bold')
        ax.text(b+m+8,y,str(b+m),va='center',fontsize=17)
    ax.set(yticks=[2,1,0],yticklabels=['Train','Val','Test'],xlim=(0,480),xticks=[])
    ax.set_title('Fixed split · benign / malignant',fontsize=19,pad=14,loc='left')
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(axis='y',length=0,pad=12)
    fig.text(.06,.055,'Source: frozen BUSI audit and manifest · blue = benign · orange = malignant',fontsize=14,color=MUTED)
    save(fig,out,'01_data_and_audit.png')

    table=primary_slide_table(pd.read_csv(data/'preprocess_feature_shift.csv'))
    table.to_csv(out/'primary_feature_relative_change_iqr.csv',index=False)
    fig=slide('Median reduces texture variation and softens lesion edges.')
    titles={'contrast':'Lesion contrast','speckle_proxy':'Background texture SD','boundary_sharpness':'Boundary gradient'}
    for j,feature in enumerate(titles):
        ax=fig.add_axes([.10+j*.302,.49,.245,.285])
        part=table[table.feature==feature].sort_values('arm')
        lo=min(0,part.q25_relative_pct.min());hi=max(0,part.q75_relative_pct.max());span=max(hi-lo,1)
        for y,row in zip([2,1,0],part.itertuples()):
            ax.plot([row.q25_relative_pct,row.q75_relative_pct],[y,y],linewidth=7,color=ARM_COLORS[row.arm],alpha=.5,solid_capstyle='round')
            ax.plot(row.median_relative_pct,y,'o',color=ARM_COLORS[row.arm],markersize=9)
            ax.text(hi+.12*span,y,f'{row.median_relative_pct:+.1f}%',fontsize=16,va='center',color=INK)
        ax.axvline(0,color='#8D999B',linewidth=1,linestyle='--',zorder=0)
        ax.set(yticks=[2,1,0],yticklabels=['E1','E2','E3'],ylim=(-.6,2.6),xlim=(lo-.1*span,hi+.48*span),xlabel='Change vs E0 (%)')
        ax.set_title(titles[feature],fontsize=19,pad=12)
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.tick_params(axis='x',labelsize=14)
    selected=pd.read_csv(data/'representative_train_images.csv')
    row=selected[selected.contrast_bin=='medium'].iloc[0]
    if row.split!='train':raise ValueError('Slide example must be the existing train selection')
    image=cv2.imread(str(root/row.image_path),cv2.IMREAD_GRAYSCALE)
    mask=cv2.imread(str(root/row.mask_path),cv2.IMREAD_GRAYSCALE)>0
    fig.text(.06,.365,f'Train example · {row.image_id} · yellow = GT · shared 0–255 display',fontsize=15,color=MUTED)
    for i,arm in enumerate(ARMS):
        ax=fig.add_axes([.06+i*.233,.095,.215,.235])
        ax.imshow(preprocess(image,arm),cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.contour(mask,levels=[.5],colors=['#FFD43B'],linewidths=1)
        ax.set_title(arm,fontsize=16,pad=4);ax.axis('off')
    fig.text(.06,.038,'Dots = paired medians; lines = IQR · all 615 images · primary proposal descriptors',fontsize=14,color=MUTED)
    save(fig,out,'02_preprocessing_feature_effects.png')

    features=pd.read_csv(data/'original_features.csv')
    summary=[]
    fig=slide('Benign images have higher original feature medians.')
    for j,feature in enumerate(titles):
        ax=fig.add_axes([.095+j*.305,.23,.235,.50])
        arrays=[features.loc[features.class_label==label,feature].dropna() for label in ['benign','malignant']]
        boxes=ax.boxplot(arrays,patch_artist=True,widths=.42,tick_labels=[f'Benign\nn={len(arrays[0])}',f'Malignant\nn={len(arrays[1])}'],
                         medianprops={'color':INK,'linewidth':2},flierprops={'marker':'.','markersize':2.5,'alpha':.4})
        for box,color in zip(boxes['boxes'],CLASS_COLORS.values()):box.set_facecolor(color);box.set_alpha(.65)
        for x,label,values in zip([1,2],['benign','malignant'],arrays):
            q25,median,q75=np.quantile(values,[.25,.5,.75])
            summary.append({'feature':feature,'class_label':label,'n_images':len(values),'median':median,'q25':q25,'q75':q75})
            # Box right edge is x+.25; use an explicit data-coordinate gap.
            ax.text(x+.50,median,f'{median:.3f}',fontsize=17,weight='bold',color=INK,
                    ha='center',va='center')
        ax.set_xlim(.5,2.9)  # Reserve room for the right-side median labels.
        ax.set_title(titles[feature],fontsize=19,pad=18)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.tick_params(labelsize=15)
    fig.text(.06,.115,'Original grayscale + GT · boxes show distributions, not diagnostic performance',fontsize=17,color=MUTED)
    fig.text(.06,.052,'Source: original E0 descriptors · image-level comparison; content-group sensitivity in notes',fontsize=14,color=MUTED)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        for label in ax.texts:
            bounds=label.get_window_extent(renderer).expanded(1.03,1.03)
            if any(bounds.overlaps(artist.get_window_extent(renderer)) for artist in [*ax.patches,*ax.lines]):
                raise ValueError('A class median label overlaps a boxplot mark')
    pd.DataFrame(summary).to_csv(out/'original_feature_class_numbers.csv',index=False)
    save(fig,out,'03_original_features_by_class.png')
    (out/'render_environment.txt').write_text(f'Font: {font}\nFigure inches: 16 x 9\nDPI: 120\nPixel dimensions: 1920 x 1080\n')
    print('Created 3 slide figures at 1920×1080')


if __name__=='__main__':build(Path.cwd())
