"""Independent lock, source, checkpoint, cohort and all-PNG metric checks; no inference."""
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .layout import sha,resolve_member,reference_inventory,verify_inputs


def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def registered(path):
    path=Path(path);digest=sha(path)
    if digest!=path.with_suffix('.sha256').read_text().split()[0]:raise ValueError('Registration SHA256 mismatch: '+str(path))
    return load(path),digest


def check_binary_metrics(prediction,truth):
    if prediction is None or prediction.dtype!=np.uint8 or prediction.shape!=truth.shape or not np.isin(prediction,[0,255]).all():
        raise ValueError('Prediction must be a native-size uint8 binary 0/255 mask')
    pred=prediction>0;tp=int(np.count_nonzero(pred&truth));fp=int(np.count_nonzero(pred&~truth));fn=int(np.count_nonzero(~pred&truth))
    return dict(dice=2*tp/max(1,2*tp+fp+fn),iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn))


def _rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def _exports(root,folder,runs,manifest):
    lookup={r['run_id']:r for r in runs}
    if len(lookup)!=len(runs):raise ValueError('Duplicate run ID')
    expected={(run_id,image_id) for run_id in lookup for image_id,row in manifest.items() if row['split'] in ('val','test')}
    masks={};values=[];maximum=0.
    for row in _rows(root/folder/'eval/per_image_metrics.csv'):
        key=(row['run_id'],row['image_id'])
        if key not in expected:raise ValueError('Unexpected/duplicate prediction row')
        expected.remove(key);meta=manifest[row['image_id']];cfg=lookup[row['run_id']]['config']
        if any(row[k]!=meta[k] for k in ('split','class_label','group_id')):raise ValueError('Prediction cohort metadata differs')
        if row['arm']!=cfg['arm'] or int(row['seed'])!=cfg['seed'] or int(row['kernel'])!=cfg['kernel'] or float(row['clip'])!=cfg['clip']:
            raise ValueError('Prediction configuration differs')
        image_id=row['image_id']
        if image_id not in masks:
            mask=cv2.imread(str(resolve_member(root,meta['mask_path'])),cv2.IMREAD_GRAYSCALE)
            if mask is None:raise ValueError('Missing GT mask')
            masks[image_id]=mask>0
        prediction=cv2.imread(str(resolve_member(root,row['pred_path'])),cv2.IMREAD_UNCHANGED)
        actual=check_binary_metrics(prediction,masks[image_id])
        error=max(abs(float(row[k])-actual[k]) for k in actual)
        if error>1e-10:raise ValueError('Prediction metrics disagree: '+row['pred_path'])
        maximum=max(maximum,error);values.append(row)
    if expected:raise ValueError('Missing prediction rows')
    for run in runs:
        path=root/folder/'runs'/run['run_id']
        if sha(path/'best.pt')!=run['checkpoint_sha256'] or load(path/'complete.json')!=run:
            raise ValueError('Checkpoint/completion provenance differs')
    return values,maximum


def verify(root):
    root=Path(root).resolve();count=verify_inputs(root)
    lock,lock_sha=registered(root/'results_v2/selection_locked.json')
    payload={k:v for k,v in lock.items() if k!='payload_sha256'}
    if hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=lock['payload_sha256']:
        raise ValueError('Main canonical lock hash differs')
    selected=load(root/'results_v2/selection.json')
    if selected['selection_locked_sha256']!=lock_sha:raise ValueError('Main selection/lock linkage differs')
    if len(lock['candidates'])!=27 or len(selected['evaluated'])!=35 or len(selected['selected'])!=20 or lock['final_seeds']!=list(range(5)):
        raise ValueError('Main experimental design differs')
    actual={(r['config']['arm'],r['config']['kernel'],r['config']['clip'],r['config']['seed']) for r in selected['selected']}
    expected={(c['arm'],c['kernel'],c['clip'],s) for c in lock['selected_configs'] for s in lock['final_seeds']}
    if actual!=expected:raise ValueError('Selected configurations do not match main lock')
    source_files=['src/experiment.py','src/model.py','src/data/dataset.py','src/data/preprocess.py']
    aggregate=hashlib.sha256(b''.join(((root/'protocol/main_model.py') if p=='src/model.py' else root/p).read_bytes() for p in source_files)).hexdigest()
    if aggregate!=lock['recipe']['code']:raise ValueError('Main frozen training source differs')
    plan,plan_sha=registered(root/'results_e4/E4_PLAN.json');e4_lock,e4_sha=registered(root/'results_e4/E4_LOCK.json')
    if e4_lock['plan_sha256']!=plan_sha or plan['reference_selection_sha256']!=lock_sha or plan['recipe']!=lock['recipe']:
        raise ValueError('E4/main lock linkage differs')
    if len(e4_lock['runs'])!=5 or e4_lock['seeds']!=list(range(5)):raise ValueError('E4 seed design differs')
    for rel,expected_sha in plan['source_sha256'].items():
        if sha(root/rel)!=expected_sha:raise ValueError('E4 registered source differs: '+rel)
    source_aggregate=hashlib.sha256(b''.join((root/rel).read_bytes() for rel in plan['source_sha256'])).hexdigest()
    if source_aggregate!=plan['current_code_sha256']:raise ValueError('E4 aggregate source differs')
    if sha(root/'protocol/e4/environment_e4.json')!=plan['environment_sha256']:
        raise ValueError('Recorded E4 environment hash differs')
    approval_path=root/'protocol/e4/reproduction_deviation_approval.json'
    approval=load(approval_path)
    if sha(approval_path)!=plan['reproduction_deviation']['approval_sha256']:
        raise ValueError('E4 deviation approval differs')
    for path,expected_sha in [(root/'results_e4/STOP.json',approval['original_stop_sha256']),
                              (root/'results_e4/repro_check/comparison.json',approval['reproduction_comparison_sha256']),
                              (root/'protocol/e4/preregistration_v1/E4_PLAN.json',approval['previous_plan_sha256'])]:
        if sha(path)!=expected_sha:raise ValueError('E4 gate/amendment evidence differs')
    freeze=load(root/'data/metadata/freeze_v1.json')
    for relative,expected_sha in freeze['files'].items():
        path=root/relative
        if relative=='results/inspection/preprocessing_train_examples.png':path=root/'protocol/data_reference.png'
        if sha(path)!=expected_sha:raise ValueError('Frozen asset differs: '+relative)
    protected=reference_inventory(root)
    manifest={r['image_id']:r for r in _rows(root/'data/manifest.csv')}
    if len(manifest)!=615 or sha(root/'data/manifest.csv')!=lock['recipe']['manifest']:raise ValueError('Frozen cohort differs')
    main_rows,main_error=_exports(root,'results_v2',selected['evaluated'],manifest)
    e4_rows,e4_error=_exports(root,'results_e4',e4_lock['runs'],manifest)
    primary={r['run_id'] for r in selected['selected']}
    chosen=[r for r in main_rows if r['run_id'] in primary]+e4_rows
    summary=[]
    for arm in ('E0','E1','E2','E3','E4'):
        part=[r for r in chosen if r['arm']==arm and r['split']=='test']
        seed_means=[float(np.mean([float(r['dice']) for r in part if int(r['seed'])==s])) for s in range(5)]
        summary.append(dict(arm=arm,mean_test_dice=float(np.mean(seed_means)),seed_sd=float(np.std(seed_means,ddof=1)),n_seeds=5,n_images=92,seed_means=seed_means))
    return dict(status='passed',retained_files_verified=count,frozen_asset_checksums=len(freeze['files']),reference_files_verified=len(protected),main_lock_sha256=lock_sha,e4_plan_sha256=plan_sha,e4_lock_sha256=e4_sha,main_models=35,selected_main_models=20,e4_models=5,main_prediction_rows=len(main_rows),e4_prediction_rows=len(e4_rows),max_abs_metric_error=max(main_error,e4_error),main_source_aggregate=aggregate,e4_source_aggregate=source_aggregate,test_dice=summary,cuda_replay_performed_here=False,training_performed=False)
