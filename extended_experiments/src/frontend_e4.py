"""Post-lock descriptive frontend analysis, with frozen feature definitions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.dataset import Lesions
from src.input_features_v2 import load_frozen_features,FEATURES
from src.model import UNet


def residual_ratio(x,residual,geom):
    h,w,top,left=geom
    original=x[top:top+h,left:left+w].astype(np.float64)
    delta=residual[top:top+h,left:left+w].astype(np.float64)
    denominator=np.linalg.norm(original)
    return float(np.linalg.norm(delta)/denominator) if denominator else np.nan


def requantize(normalized):
    return np.rint(np.asarray(normalized,dtype=np.float64)*255).clip(0,255).astype(np.uint8)


@torch.inference_mode()
def run():
    from src.experiment_e4 import ROOT,require_evaluation_lock,configure,validate_plan,check_protected,log
    configure();validate_plan();lock,_=require_evaluation_lock(ROOT)
    if not (ROOT/'eval/per_image_metrics.csv').is_file():raise ValueError('Frontend cohort inference follows locked evaluation only')
    manifest=pd.read_csv('data/manifest.csv');rows=manifest.to_dict('records')
    dataset=Lesions(rows,'E4',3,2.,0)
    frozen=load_frozen_features('../Yishan')
    baseline=pd.read_csv('results_v2/analysis/input_descriptors.csv',float_precision='round_trip').query("arm=='E0' and scale=='learned_stem1'").set_index('image_id')
    representatives=pd.read_csv('../Yishan/results/analysis_v2/representative_train_images.csv')
    if len(representatives)!=3 or set(representatives.contrast_bin)!={'low','medium','high'}:raise ValueError('Frozen representative train images differ')
    representative_ids=representatives.image_id.to_list();indices={r['image_id']:i for i,r in enumerate(rows)}
    originals=np.stack([dataset[indices[ident]][0].numpy()[0] for ident in representative_ids])
    visual=np.zeros((3,5,256,256),np.float32);kernels=[];ratios=[];features=[]
    for record in sorted(lock['runs'],key=lambda r:r['config']['seed']):
        seed=record['config']['seed'];cfg=record['config']
        net=UNet(width=cfg['width'],stem=cfg['stem'],learned_input=True).to('cuda')
        net.load_state_dict(torch.load(ROOT/'runs'/record['run_id']/'best.pt',map_location='cuda',weights_only=True));net.eval()
        weights=net.front[0].weight.cpu().numpy()[:,0];kernels.append(weights)
        for start in range(0,len(rows),16):
            batch=torch.stack([dataset[i][0] for i in range(start,min(start+16,len(rows)))]).to('cuda')
            residuals=net.front(batch).cpu().numpy()[:,0];original=batch.cpu().numpy()[:,0]
            for j,(x,delta) in enumerate(zip(original,residuals)):
                i=start+j;meta=rows[i];geom=dataset.native[i][0];h,w,top,left=geom;changed=x+delta
                valid=changed[top:top+h,left:left+w]
                ratio=residual_ratio(x,delta,geom)
                ratios.append(dict(image_id=meta['image_id'],split=meta['split'],seed=seed,residual_L2_ratio=ratio,
                                   valid_pixels=h*w,clipped_fraction=float(((valid<0)|(valid>1)).mean()),
                                   raw_changed_min=float(valid.min()),raw_changed_max=float(valid.max()),
                                   checkpoint_sha256=record['checkpoint_sha256']))
                measured=frozen.compute_features(requantize(changed),dataset.items[i][1])
                for name in FEATURES:
                    reference=float(baseline.loc[meta['image_id'],name]);value=float(measured[name])
                    relative=(value-reference)/reference if np.isfinite([value,reference]).all() and abs(reference)>1e-12 else np.nan
                    features.append(dict(image_id=meta['image_id'],split=meta['split'],seed=seed,arm='E4',feature=name,
                                         value=value,e0_value=reference,absolute_change=value-reference,relative_change=relative))
                if meta['image_id'] in representative_ids:visual[representative_ids.index(meta['image_id']),seed]=delta
        print('FRONTEND_DESCRIBED',seed,flush=True)
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    ratios=pd.DataFrame(ratios);features=pd.DataFrame(features)
    summaries=[]
    for seed,part in ratios.groupby('seed'):
        finite=part.residual_L2_ratio.dropna();q=finite.quantile([.25,.5,.75])
        summaries.append(dict(seed=seed,n_images=len(part),n_valid=len(finite),median=q.loc[.5],q25=q.loc[.25],q75=q.loc[.75],iqr=q.loc[.75]-q.loc[.25],
                              median_clipped_fraction=part.clipped_fraction.median(),max_clipped_fraction=part.clipped_fraction.max()))
    shifts=[]
    for (seed,feature),part in features.groupby(['seed','feature']):
        finite=part.relative_change.dropna();q=finite.quantile([.25,.5,.75])
        shifts.append(dict(arm='E4',seed=seed,feature=feature,n_images=615,n_valid=len(finite),median=q.loc[.5],q25=q.loc[.25],q75=q.loc[.75],iqr=q.loc[.75]-q.loc[.25]))
    legacy=pd.read_csv('results_v2/analysis/input_shift_summary.csv').query("scale=='learned_stem1'")
    for row in legacy.itertuples():
        shifts.append(dict(arm=row.arm,seed=-1,feature=row.feature,n_images=row.n_images,n_valid=row.relative_n_valid,
                           median=row.relative_median,q25=row.relative_q25,q75=row.relative_q75,iqr=row.relative_iqr))
    shifts=pd.DataFrame(shifts);directions=[]
    for name,part in shifts[shifts.arm=='E4'].groupby('feature'):
        directions.append(dict(feature=name,positive_seed_medians=int((part['median']>0).sum()),negative_seed_medians=int((part['median']<0).sum()),
                               zero_seed_medians=int(part['median'].eq(0).sum()),missing_seed_medians=int(part['median'].isna().sum()),
                               minimum_seed_median=part['median'].min(),maximum_seed_median=part['median'].max()))
    kernel_rows=[]
    for seed,array in enumerate(kernels):
        for channel,weight in enumerate(array):kernel_rows.append(dict(seed=seed,kernel=channel,**{f'w{i}':float(v) for i,v in enumerate(weight.ravel())}))
    np.savez_compressed(out/'frontend_visual_arrays.npz',original=originals,residual=visual,kernels=np.stack(kernels),image_id=np.array(representative_ids),stratum=representatives.contrast_bin.to_numpy(dtype=str))
    for name,data in dict(frontend_residual_ratios=ratios,frontend_residual_summary=pd.DataFrame(summaries),frontend_feature_changes=features,
                          frontend_shift_summary=shifts,frontend_direction_consistency=pd.DataFrame(directions),frontend_kernels=pd.DataFrame(kernel_rows),
                          frontend_representatives=representatives).items():data.to_csv(out/f'{name}.csv',index=False)
    methods=dict(cohort=615,models=5,ratio='L2 residual / L2 original, valid letterbox rectangle only, float64 norms',
                 descriptor_API='unchanged Yishan/src/analysis/features.py',descriptor_quantization='nearest-even round255*x, clip[0,255], uint8',
                 descriptor_support='unchanged letterbox nearest-neighbor GT; descriptor sensitivity only',
                 model_transform='raw float32 x+front(x) is not clipped for network inference; clipping is only the existing frozen descriptor API approximation',
                 clipping='fraction reported within valid rectangle; full256grid passed to frozen descriptor API as in learned_stem1',
                 baseline='immutable results_v2 learned_stem1 E0 descriptors and E1/E2/E3 shifts',
                 representative_source='immutable representative_train_images.csv',test_used_for_model_choice=False,
                 protected_files_checked=check_protected())
    (out/'frontend_methods.json').write_text(json.dumps(methods,indent=2)+'\n',encoding='utf-8')
    log('Frontend analysis complete:3075 image/seed residual ratios,9225 descriptor-change rows; fixed3 train examples and20 kernels retained. No structure/recipe tuning.')


if __name__=='__main__':run()
