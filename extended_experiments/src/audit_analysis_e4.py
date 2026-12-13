"""Independent weighted-count bootstrap and source-to-table checks after E4 eval."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def run():
    root=Path('results_e4');a=root/'analysis';errors=[]
    old=pd.read_csv('results_v2/eval/per_image_metrics.csv',float_precision='round_trip')
    selection=json.loads(Path('results_v2/selection.json').read_text())['selected']
    old=old[old.run_id.isin([r['run_id'] for r in selection])]
    new=pd.read_csv(root/'eval/per_image_metrics.csv',float_precision='round_trip')
    raw=pd.concat([old,new],ignore_index=True)
    source=pd.read_csv(a/'per_image_metrics.csv',float_precision='round_trip')
    keys=['split','run_id','image_id'];cols=['dice','iou','precision','recall']
    left=raw.set_index(keys).sort_index();right=source.set_index(keys).sort_index()
    assert left.index.equals(right.index) and len(raw)==4625
    np.testing.assert_allclose(left[cols],right[cols],rtol=0,atol=1e-12)
    summary=pd.read_csv(a/'primary_summary.csv',float_precision='round_trip').set_index(['split','subset','arm','metric'])
    seed_table=pd.read_csv(a/'by_seed.csv',float_precision='round_trip').set_index(['split','subset','arm','seed'])
    assert len(summary)==120 and len(seed_table)==150
    for split,frame in raw.groupby('split'):
        for subset in ['all','benign','malignant']:
            part=frame if subset=='all' else frame[frame.class_label==subset]
            for arm,data in part.groupby('arm'):
                for metric in cols:
                    values=[]
                    for seed,scores in data.groupby('seed'):
                        value=float(np.mean(scores[metric]));values.append(value)
                        errors.append(abs(value-seed_table.loc[(split,subset,arm,seed),metric]))
                    actual=summary.loc[(split,subset,arm,metric)]
                    errors += [abs(np.mean(values)-actual['mean']),abs(np.std(values,ddof=1)-actual.seed_sd)]
    paired=pd.read_csv(a/'paired_intervals.csv',float_precision='round_trip')
    assert len(paired)==42
    for row in paired.itertuples():
        data=raw[raw.split==row.split]
        if row.subset!='all':data=data[data.class_label==row.subset]
        treated,control=row.comparison.split('-')
        wide=data.pivot(index=['image_id','seed'],columns='arm',values='dice')
        delta=(wide[treated]-wide[control]).unstack('seed').sort_index().sort_index(axis=1).to_numpy()
        n,k=delta.shape;assert k==5 and np.isfinite(delta).all()
        rng=np.random.default_rng(20261203);di=rng.integers(n,size=(5000,n));ds=rng.integers(k,size=(5000,k))
        wi=np.zeros((5000,n));ws=np.zeros((5000,k));rep=np.arange(5000)[:,None]
        np.add.at(wi,(rep,di),1);np.add.at(ws,(rep,ds),1)
        # Independent implementation: multiplicity weights, not sampled matrices.
        two=np.quantile(np.einsum('ri,ij,rj->r',wi,delta,ws,optimize=True)/(n*k),[.025,.975])
        image=np.quantile((wi@delta.mean(1))/n,[.025,.975]);seed=delta.mean(0);mean=seed.mean()
        half=t.ppf(.975,4)*seed.std(ddof=1)/np.sqrt(5)
        expected=dict(mean=mean,two_way_lower=two[0],two_way_upper=two[1],image_lower=image[0],image_upper=image[1],
                      seed_lower=mean-half,seed_upper=mean+half,seed_delta_sd=seed.std(ddof=1))
        errors += [abs(value-getattr(row,name)) for name,value in expected.items()]
    failures=pd.read_csv(a/'run_failure_rates.csv').set_index(['split','run_id'])
    assert len(failures)==50
    for (split,ident),part in raw.groupby(['split','run_id']):
        assert failures.loc[(split,ident),'failure_count']==int((part.dice<.05).sum())
        errors.append(abs(failures.loc[(split,ident),'failure_rate']-np.mean(part.dice<.05)))
    trims=pd.read_csv(a/'trimmed_E4_E0.csv').set_index(['split','trim_n'])
    influential=pd.read_csv(a/'influential_images_all_seeds.csv',float_precision='round_trip')
    assert len(influential)==100
    for split,part in raw.groupby('split'):
        wide=part.pivot(index=['image_id','seed'],columns='arm',values='dice')
        image=(wide.E4-wide.E0).groupby('image_id').mean()
        ordered=sorted(image.index,key=lambda ident:(-abs(image[ident]),ident))
        for removed in [0,2,5]:errors.append(abs(np.mean([image[ident] for ident in ordered[removed:]])-trims.loc[(split,removed),'mean']))
        actual=influential[influential.split==split]
        expected=part[part.arm.isin(['E0','E4']) & part.image_id.isin(ordered[:5])]
        assert set(actual.image_id)==set(ordered[:5]) and len(actual)==50
        np.testing.assert_allclose(actual.set_index(keys).sort_index()[cols],expected.set_index(keys).sort_index()[cols],rtol=0,atol=1e-12)
        np.testing.assert_allclose(actual.delta,actual.image_id.map(image),rtol=0,atol=1e-12)
    cases=pd.read_csv(a/'specified_case_scores.csv')
    assert len(cases)==50
    expected=raw[raw.image_id.isin(['benign_349','benign_361'])]
    np.testing.assert_allclose(cases.set_index(keys).sort_index()[cols],expected.set_index(keys).sort_index()[cols],rtol=0,atol=1e-12)
    ratio=pd.read_csv(a/'frontend_residual_ratios.csv',float_precision='round_trip')
    rs=pd.read_csv(a/'frontend_residual_summary.csv',float_precision='round_trip').set_index('seed')
    assert len(ratio)==3075 and not ratio.duplicated(['seed','image_id']).any()
    for seed,part in ratio.groupby('seed'):
        assert len(part)==615
        values=part.residual_L2_ratio.dropna().to_numpy();q=np.quantile(values,[.25,.5,.75])
        errors += [abs(rs.loc[seed,name]-value) for name,value in dict(q25=q[0],median=q[1],q75=q[2],iqr=q[2]-q[0]).items()]
    changes=pd.read_csv(a/'frontend_feature_changes.csv',float_precision='round_trip')
    shifts=pd.read_csv(a/'frontend_shift_summary.csv',float_precision='round_trip').set_index(['arm','seed','feature'])
    assert len(changes)==9225 and len(shifts)==24
    for (seed,feature),part in changes.groupby(['seed','feature']):
        assert len(part)==615
        relative=np.where(np.abs(part.e0_value)>1e-12,(part.value-part.e0_value)/part.e0_value,np.nan)
        np.testing.assert_allclose(relative,part.relative_change,rtol=0,atol=1e-12,equal_nan=True)
        values=relative[np.isfinite(relative)];q=np.quantile(values,[.25,.5,.75]) if len(values) else np.full(3,np.nan)
        for name,value in dict(q25=q[0],median=q[1],q75=q[2],iqr=q[2]-q[0]).items():
            observed=shifts.loc[('E4',seed,feature),name]
            if np.isnan(value):assert np.isnan(observed)
            else:errors.append(abs(observed-value))
    legacy=pd.read_csv('results_v2/analysis/input_shift_summary.csv',float_precision='round_trip').query("scale=='learned_stem1'")
    for row in legacy.itertuples():
        errors += [abs(shifts.loc[(row.arm,-1,row.feature),name]-getattr(row,'relative_'+name)) for name in ['median','q25','q75','iqr']]
    directions=pd.read_csv(a/'frontend_direction_consistency.csv').set_index('feature')
    for feature,part in shifts.loc['E4'].reset_index().groupby('feature'):
        values=part['median'];row=directions.loc[feature]
        assert row.positive_seed_medians==int((values>0).sum())
        assert row.negative_seed_medians==int((values<0).sum())
        assert row.zero_seed_medians==int((values==0).sum())
        assert row.missing_seed_medians==int(values.isna().sum())
    maximum=float(max(errors));assert maximum<1e-12,maximum
    result=dict(status='passed',summary_cells=120,seed_metric_cells=600,paired_rows=42,
                paired_checks='independent image/seed multiplicity-weight implementation of two-way bootstrap; image/bootstrap/seed t statistics',
                run_failure_rows=50,influential_seed_scores=100,predefined_case_scores=50,frontend_ratios=3075,frontend_descriptor_shifts=9225,max_abs_numeric_error=maximum)
    (root/'provenance/analysis_numeric_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':run()
