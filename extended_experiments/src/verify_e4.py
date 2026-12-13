"""Independent all-PNG metrics, checkpoint binding and recorded-CUDA replay."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import experiment as exp
from src.data.dataset import Lesions,restore
from src.model import UNet


@torch.inference_mode()
def run():
    from src.experiment_e4 import ROOT,configure,validate_plan,require_evaluation_lock,check_protected,log
    configure();validate_plan();lock,lock_sha=require_evaluation_lock(ROOT)
    metrics=pd.read_csv(ROOT/'eval/per_image_metrics.csv',float_precision='round_trip')
    manifest=pd.read_csv('data/manifest.csv').set_index('image_id')
    if len(metrics)!=925 or metrics.duplicated(['run_id','image_id','split']).any():raise ValueError('Metric grid differs')
    checks=[];replays=[]
    for record in lock['runs']:
        cfg=record['config'];part=metrics[metrics.run_id==record['run_id']]
        for split,n in [('val',93),('test',92)]:
            subset=part[part.split==split]
            if len(subset)!=n or set(subset.image_id)!=set(manifest[manifest.split==split].index):raise ValueError('Missing native cohort')
        for row in part.itertuples():
            truth=manifest.loc[row.image_id]
            if row.seed!=cfg['seed'] or row.arm!='E4' or row.kernel!=3 or row.clip!=2.:raise ValueError('Metric config differs')
            if row.group_id!=truth.group_id or row.class_label!=truth.class_label or row.split!=truth.split:raise ValueError('Metric metadata differs')
            path=Path(row.pred_path)
            if path.is_absolute() or '..' in path.parts:raise ValueError('Invalid prediction path')
            pred=cv2.imread(str(path),cv2.IMREAD_UNCHANGED);gt=cv2.imread(str(truth.mask_path),0)>0
            if pred is None or pred.dtype!=np.uint8 or pred.shape!=gt.shape or not np.isin(pred,[0,255]).all():raise ValueError('Invalid native prediction')
            actual=exp.scores(pred>0,gt)
            error=max(abs(getattr(row,name)-value) for name,value in actual.items())
            if error>1e-12:raise ValueError('PNG/GT metrics differ')
            checks.append(dict(run_id=row.run_id,image_id=row.image_id,split=row.split,max_abs_metric_error=error))
        net=UNet(width=cfg['width'],stem=cfg['stem'],learned_input=True).to('cuda')
        net.load_state_dict(torch.load(ROOT/'runs'/record['run_id']/'best.pt',map_location='cuda',weights_only=True));net.eval()
        rows=manifest.reset_index().query("split=='test'").to_dict('records')
        ds=Lesions(rows,'E4',3,2.,cfg['seed']);images=next(iter(DataLoader(ds,batch_size=cfg['batch'])))[0]
        probabilities=net(images.to('cuda')).sigmoid().cpu().numpy()[:,0];differences=[]
        indexed=part.set_index(['split','image_id'])
        for i,p in enumerate(probabilities):
            geom,gt=ds.native[i];restored=restore(p,geom,gt.shape)
            stored=cv2.imread(str(indexed.loc[('test',rows[i]['image_id']),'pred_path']),0)>0
            differences.append(float(np.mean(restored!=stored)))
        if max(differences)>=1e-4:raise ValueError('Recorded CUDA replay differs')
        replays.append(dict(run_id=record['run_id'],device='cuda',images=len(differences),max_differing_fraction=max(differences)))
    out=ROOT/'provenance';pd.DataFrame(checks).to_csv(out/'png_metric_checks.csv',index=False)
    result=dict(status='passed',E4_LOCK_sha256=lock_sha,png_metric_rows=925,checkpoint_replays=5,replays=replays,protected_files_checked=check_protected())
    (out/'verification_e4.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    log('Independent native PNG/GT metrics verified925/925; all5 recorded-CUDA first-test-batch replays passed; v2 untouched.')
    print(json.dumps(result,indent=2))


if __name__=='__main__':run()
