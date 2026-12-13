"""Exploratory supplementary gain-invariant ratios; primary features stay fixed."""
from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd

from src.analysis.dataset_v2 import describe, strata
from src.data.preprocess import ARMS, preprocess

METRICS = ('background_cv', 'edge_to_texture_ratio')


@dataclass(frozen=True)
class Regions:
    shape: tuple
    tissue: np.ndarray
    boundary: np.ndarray
    patches: tuple
    note: str


def background_regions(original_u8, mask_u8, patch_size=16):
    """Select spatial supports once from E0 and original GT, for all four arms."""
    if original_u8.dtype != np.uint8 or original_u8.ndim != 2 or mask_u8.shape != original_u8.shape:
        raise ValueError('Expected native uint8 grayscale image and matching GT')
    if mask_u8.ndim != 2 or not set(np.unique(mask_u8)).issubset({0,1,255}):
        raise ValueError('Expected binary GT')
    lesion = mask_u8 > 0
    tissue = original_u8 > 5
    if not lesion.any():
        return Regions(original_u8.shape, tissue, lesion, (), 'empty_mask')
    radius = max(3, round(.02*min(original_u8.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    dilated = cv2.dilate(lesion.astype(np.uint8),kernel)>0
    eroded = cv2.erode(lesion.astype(np.uint8),np.ones((3,3),np.uint8),
                        borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    patches=[]
    for y in range(0,original_u8.shape[0]-patch_size+1,patch_size):
        for x in range(0,original_u8.shape[1]-patch_size+1,patch_size):
            area=(slice(y,y+patch_size),slice(x,x+patch_size))
            if not dilated[area].any() and tissue[area].mean()>=.95:
                patches.append(area)
    return Regions(original_u8.shape,tissue,lesion & ~eroded,tuple(patches),
                   'ok' if patches else 'no_valid_background_patches')


def aggregate_patch_metrics(means, stds, gradients, boundary_gradient):
    means,stds,gradients = [np.asarray(x,dtype=float) for x in (means,stds,gradients)]
    if not (len(means)==len(stds)==len(gradients)):
        raise ValueError('Patch measurements must be matched')
    valid = np.isfinite(means)&np.isfinite(stds)&(means>0)
    cv = float(np.median(stds[valid]/means[valid])) if valid.any() else np.nan
    finite_gradient = gradients[np.isfinite(gradients)]
    texture = float(np.median(finite_gradient)) if len(finite_gradient) else np.nan
    ratio = float(boundary_gradient/texture) if np.isfinite(boundary_gradient) and texture>0 else np.nan
    notes=[]
    if not len(means): notes.append('no_valid_background_patches')
    if len(means) and not valid.all(): notes.append('nonpositive_or_missing_patch_mean')
    if texture==0: notes.append('zero_background_gradient')
    if not np.isfinite(boundary_gradient): notes.append('missing_boundary')
    return {'background_cv':cv,'edge_to_texture_ratio':ratio,
            'background_patch_mean_median':float(np.median(means)) if len(means) else np.nan,
            'background_patch_sd_median':float(np.median(stds)) if len(stds) else np.nan,
            'background_patch_gradient_median':texture,'boundary_gradient':float(boundary_gradient),
            'cv_valid_patches':int(valid.sum()),'validity_note':';'.join(notes) or 'ok'}


def compute_supplementary(image, regions):
    """Use positive global gain cancellation, without epsilon, clipping or refitting."""
    if image.shape != regions.shape or image.ndim!=2 or not np.isfinite(image).all() or (image<0).any():
        raise ValueError('Image must be finite, nonnegative and match the fixed regions')
    intensity=image.astype(np.float64)
    normalized=intensity/255.
    gx=cv2.Sobel(normalized,cv2.CV_64F,1,0,ksize=3,scale=1/8)
    gy=cv2.Sobel(normalized,cv2.CV_64F,0,1,ksize=3,scale=1/8)
    gradient=np.hypot(gx,gy)
    means,stds,gradients=[],[],[]
    pixels=0
    for area in regions.patches:
        support=regions.tissue[area]
        # Raw intensity units preserve exact zero SD for constant uint8 patches.
        # CV is dimensionless, so division by 255 before this ratio is unnecessary.
        values=intensity[area][support]
        means.append(float(values.mean()));stds.append(float(values.std(ddof=0)))
        gradients.append(float(gradient[area][support].mean()))
        pixels+=len(values)
    boundary=float(gradient[regions.boundary].mean()) if regions.boundary.any() else np.nan
    result=aggregate_patch_metrics(means,stds,gradients,boundary)
    if regions.note!='ok':
        result['validity_note']=';'.join(dict.fromkeys([regions.note,*result['validity_note'].split(';')]))
    return {**result,'background_patches':len(regions.patches),'background_pixels':pixels,
            'boundary_pixels':int(regions.boundary.sum())}


def paired_changes(frame):
    if frame.duplicated(['image_id','arm']).any() or any(set(p.arm)!=set(ARMS) for _,p in frame.groupby('image_id')):
        raise ValueError('Each image must have exactly one E0–E3 row')
    base=frame[frame.arm=='E0'].set_index('image_id')
    result=frame[frame.arm!='E0'].copy().sort_values(['image_id','arm'])
    for name in METRICS:
        baseline=result.image_id.map(base[name])
        result[f'baseline_{name}']=baseline
        result[f'delta_{name}']=result[name]-baseline
        result[f'relative_pct_{name}']=100*result[f'delta_{name}']/baseline.where(baseline!=0)
    result['baseline_validity_note']=result.image_id.map(base.validity_note)
    return result.reset_index(drop=True)


def summarize_changes(changes):
    records=[]
    for split,label,part in strata(changes):
        for arm in ARMS[1:]:
            selected=part[part.arm==arm]
            for name in METRICS:
                absolute=describe(selected[f'delta_{name}'])
                relative=describe(selected[f'relative_pct_{name}'])
                finite=selected.loc[np.isfinite(selected[f'delta_{name}']),f'delta_{name}']
                records.append({'split':split,'class_label':label,'arm':arm,'metric':name,
                    **{f'delta_{k}':v for k,v in absolute.items()},
                    **{f'relative_pct_{k}':v for k,v in relative.items()},
                    'median_e0':selected[f'baseline_{name}'].median(),'median_processed':selected[name].median(),
                    'n_increased':int((finite>0).sum()),'n_decreased':int((finite<0).sum()),'n_unchanged':int((finite==0).sum())})
    return pd.DataFrame(records)


def summarize_components(frame):
    base=frame[frame.arm=='E0'].set_index('image_id')
    rows=[]
    for arm in ARMS[1:]:
        part=frame[frame.arm==arm]
        for column in ('boundary_gradient','background_patch_gradient_median','background_patch_mean_median','background_patch_sd_median'):
            baseline=part.image_id.map(base[column])
            relative=100*(part[column]-baseline)/baseline.where(baseline!=0)
            rows.append({'split':'all','class_label':'all','arm':arm,'component':column,'n_pairs':int(np.isfinite(relative).sum()),
                         'q25_relative_pct':relative.quantile(.25),'median_relative_pct':relative.median(),'q75_relative_pct':relative.quantile(.75)})
    return pd.DataFrame(rows)


def run_supplementary(root):
    root=Path(root).resolve();out=root/'results/analysis_v2/supplementary_scale_invariant';out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(root/'data/manifest.csv');records=[]
    for i,row in enumerate(manifest.to_dict('records'),1):
        image=cv2.imread(str(root/row['image_path']),cv2.IMREAD_GRAYSCALE)
        mask=cv2.imread(str(root/row['mask_path']),cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None: raise ValueError(f"Missing source {row['image_id']}")
        regions=background_regions(image,mask)
        for arm in ARMS:
            records.append({**row,'arm':arm,**compute_supplementary(preprocess(image,arm),regions)})
        if i%100==0 or i==len(manifest):print(f'Supplementary features {i}/{len(manifest)}',flush=True)
    frame=pd.DataFrame(records);changes=paired_changes(frame);summary=summarize_changes(changes)
    primary=pd.read_csv(root/'results/analysis_v2/features_e0_e3.csv')
    comparison=frame[['image_id','arm','boundary_gradient']].merge(primary[['image_id','arm','boundary_sharpness']],on=['image_id','arm'],validate='one_to_one')
    max_error=float((comparison.boundary_gradient-comparison.boundary_sharpness).abs().max())
    if max_error>1e-14:raise ValueError('Supplementary numerator does not reproduce primary boundary sharpness')
    for name,table in [('per_image_metrics',frame),('paired_changes',changes),('paired_change_summary',summary),
                       ('component_change_summary',summarize_components(frame))]:
        table.to_csv(out/f'{name}.csv',index=False)
    status={'status':'completed_supplementary_only','n_images':len(manifest),'arm_rows':len(frame),'paired_rows':len(changes),
            'missing_background_cv':int(frame.background_cv.isna().sum()),'missing_edge_to_texture_ratio':int(frame.edge_to_texture_ratio.isna().sum()),
            'max_boundary_numerator_error_vs_primary':max_error,'background_region_source':'E0 fixed across E0–E3',
            'preregistered':False,'main_features_file_modified':False}
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    return frame,changes,summary
