"""Post-lock E4 statistics; reads immutable E0-E3 exports without inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

METRICS=['dice','iou','precision','recall']
ARMS=['E0','E1','E2','E3','E4']
COMPARISONS=[('E4','E0'),('E4','E1'),('E4','E2'),('E4','E3'),('E1','E0'),('E2','E0'),('E3','E0')]


def intervals(matrix,repetitions=5000):
    matrix=np.asarray(matrix,float)
    if matrix.ndim!=2 or min(matrix.shape)<2 or not np.isfinite(matrix).all():
        raise ValueError('Intervals require a complete finite image-by-seed paired matrix')
    n,k=matrix.shape; rng=np.random.default_rng(20261203)
    image_draw=rng.integers(n,size=(repetitions,n))
    seed_draw=rng.integers(k,size=(repetitions,k))
    samples=matrix[image_draw[:,:,None],seed_draw[:,None,:]].mean((1,2))
    two=np.quantile(samples,[.025,.975])
    image=np.quantile(matrix.mean(1)[image_draw].mean(1),[.025,.975])
    means=matrix.mean(0); mean=float(means.mean()); sd=float(means.std(ddof=1))
    half=float(t.ppf(.975,k-1)*sd/np.sqrt(k))
    return dict(mean=mean,two_way_lower=float(two[0]),two_way_upper=float(two[1]),
                image_lower=float(image[0]),image_upper=float(image[1]),seed_lower=mean-half,seed_upper=mean+half,
                seed_delta_sd=sd,n_images=n,n_seeds=k,repetitions=repetitions,rng_seed=20261203)


def paired_matrix(frame,treatment,comparator):
    p=frame[frame.arm.isin([treatment,comparator])]
    if p.duplicated(['image_id','seed','arm']).any(): raise ValueError('Duplicate paired cell')
    wide=p.pivot(index=['image_id','seed'],columns='arm',values='dice')
    if set(wide.columns)!={treatment,comparator} or wide.isna().any().any(): raise ValueError('Incomplete paired arms')
    delta=(wide[treatment]-wide[comparator]).unstack('seed').sort_index().sort_index(axis=1)
    if delta.isna().any().any() or set(delta.columns)!=set(range(5)): raise ValueError('Missing paired image/seed cell')
    return delta.to_numpy(),delta.index.to_list(),delta.columns.to_list()


def load_metrics():
    from src.experiment_e4 import ROOT,require_evaluation_lock,check_protected
    lock,_=require_evaluation_lock(ROOT);check_protected()
    selected=json.loads(Path('results_v2/selection.json').read_text())['selected']
    baseline=pd.read_csv('results_v2/eval/per_image_metrics.csv',float_precision='round_trip')
    baseline=baseline[baseline.run_id.isin([r['run_id'] for r in selected])].copy()
    added=pd.read_csv(ROOT/'eval/per_image_metrics.csv',float_precision='round_trip')
    if set(added.run_id)!={r['run_id'] for r in lock['runs']} or len(added)!=925: raise ValueError('E4 export provenance/count differs')
    merged=pd.concat([baseline,added],ignore_index=True)
    truth=pd.read_csv('data/manifest.csv').set_index('image_id')
    if len(merged)!=4625 or merged.duplicated(['arm','seed','split','image_id']).any(): raise ValueError('Unexpected combined metric cells')
    for key in ['group_id','class_label','split']:
        if not np.array_equal(merged[key],merged.image_id.map(truth[key])): raise ValueError('Frozen cohort metadata differs')
    for (split,arm,seed),part in merged.groupby(['split','arm','seed']):
        expected=truth[truth.split==split]
        if set(part.image_id)!=set(expected.index): raise ValueError('Incomplete cohort')
    if set(merged.arm)!=set(ARMS) or set(merged.seed)!=set(range(5)): raise ValueError('Unplanned arm/seed')
    return merged


def main_tables(metrics):
    seed_rows=[]
    for split,part in metrics.groupby('split'):
        for subset in ['all','benign','malignant']:
            data=part if subset=='all' else part[part.class_label==subset]
            for (arm,seed),group in data.groupby(['arm','seed']):
                seed_rows.append(dict(split=split,subset=subset,arm=arm,seed=seed,n_images=len(group),
                                      **group[METRICS].mean().to_dict()))
    seeds=pd.DataFrame(seed_rows); rows=[]
    for (split,subset,arm),part in seeds.groupby(['split','subset','arm']):
        for metric in METRICS:
            rows.append(dict(split=split,subset=subset,arm=arm,metric=metric,mean=part[metric].mean(),
                             seed_sd=part[metric].std(ddof=1),n_seeds=len(part),n_images=int(part.n_images.iloc[0])))
    return seeds,pd.DataFrame(rows)


def run():
    from src.experiment_e4 import ROOT,log,read_registered,check_protected
    metrics=load_metrics();out=ROOT/'analysis';out.mkdir(exist_ok=True)
    seeds,summary=main_tables(metrics)
    old=pd.read_csv('results_v2/analysis/primary_summary.csv',float_precision='round_trip')
    new=summary[(summary.split=='test')&summary.arm.ne('E4')]
    joined=new.merge(old,on=['subset','arm','metric'],validate='one_to_one',suffixes=('_e4report','_v2'))
    error=max(float((joined[f'{key}_e4report']-joined[f'{key}_v2']).abs().max()) for key in ['mean','seed_sd'])
    if len(joined)!=48 or error>1e-12: raise ValueError('Original v2 primary summary changed')
    effects=[];paired=[]
    for split,frame in metrics.groupby('split'):
        for treatment,comparator in COMPARISONS:
            name=f'{treatment}-{comparator}'
            for subset in ['all','benign','malignant']:
                part=frame if subset=='all' else frame[frame.class_label==subset]
                matrix,ids,seed_ids=paired_matrix(part,treatment,comparator)
                effects.append(dict(split=split,subset=subset,comparison=name,
                                    role='primary' if name=='E4-E0' else 'secondary' if treatment=='E4' else 'harmonized_reference',
                                    **intervals(matrix)))
                if subset=='all':
                    for i,ident in enumerate(ids):
                        for j,seed in enumerate(seed_ids): paired.append(dict(split=split,comparison=name,image_id=ident,seed=seed,delta=matrix[i,j]))
    paired=pd.DataFrame(paired);trim=[];top=[]
    for split,part in paired[paired.comparison=='E4-E0'].groupby('split'):
        image=part.groupby('image_id',as_index=False).delta.mean()
        image=image.assign(abs_delta=image.delta.abs()).sort_values(['abs_delta','image_id'],ascending=[False,True])
        for n in [0,2,5]:trim.append(dict(split=split,trim_n=n,n_remaining=len(image)-n,mean=image.iloc[n:].delta.mean(),removed_ids=';'.join(image.head(n).image_id)))
        scores=metrics[(metrics.split==split)&metrics.arm.isin(['E0','E4'])&metrics.image_id.isin(image.head(5).image_id)].copy()
        top.append(scores.merge(image.head(5)[['image_id','delta','abs_delta']],on='image_id'))
    failure=metrics.groupby(['split','run_id','arm','seed'],as_index=False).agg(n_images=('image_id','size'),failure_count=('dice',lambda x:int((x<.05).sum())),failure_rate=('dice',lambda x:float((x<.05).mean())))
    curves=[]
    for arm in ['E0','E4']:
        for seed in range(5):
            folder=Path('results_v2/runs')/f'E0_k3_c2_s{seed}' if arm=='E0' else ROOT/'runs'/f'E4_s{seed}'
            record=json.loads((folder/'complete.json').read_text());history=pd.read_csv(folder/'history.csv')
            history=history.assign(arm=arm,seed=seed,run_id=record['run_id'],best_epoch=record['best_epoch'],retained=history.epoch.eq(record['best_epoch']))
            curves.append(history)
    tables=dict(per_image_metrics=metrics,by_seed=seeds,primary_summary=summary,paired_intervals=pd.DataFrame(effects),
                paired_seed_image_deltas=paired,run_failure_rates=failure,trimmed_E4_E0=pd.DataFrame(trim),
                influential_images_all_seeds=pd.concat(top,ignore_index=True),
                specified_case_scores=metrics[metrics.image_id.isin(['benign_349','benign_361'])],
                learning_history=pd.concat(curves,ignore_index=True),baseline_summary_agreement=joined)
    for name,frame in tables.items():frame.to_csv(out/f'{name}.csv',index=False)
    protocol=dict(E4_PLAN_sha256=read_registered(ROOT/'E4_PLAN.json')[1],E4_LOCK_sha256=read_registered(ROOT/'E4_LOCK.json')[1],
                  baseline_summary_max_error=error,matched_seeds=list(range(5)),bootstrap='Independent image and matched-seed axes, replacement,5000,RNG20261203,percentile95%',
                  ordering='sorted image_id and seed; fresh fixed RNG for each comparison/subset/split',
                  image_sensitivity='same image draws, average all original paired seeds',seed_sensitivity='paired seed means, Student t df4',
                  scope='Conditional on chosen fixed configurations and this dataset; no configuration/recipe-selection uncertainty; five seeds only',
                  baseline_source='Immutable selected runIDs from results_v2; no baseline training/inference',protected_files_checked=check_protected())
    (out/'statistical_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    log(f'E4 paired/summary statistics complete:4625 image/run rows,48 original summary cells agree within {error};42paired Dice rows with primary two-way CIs. No baseline outputs modified.')
    print(json.dumps(protocol,indent=2))


if __name__=='__main__':
    run()
