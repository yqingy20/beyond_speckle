"""Verify every prediction against GT, checkpoint hashes, keys and replayed models."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from src.data.audit import file_sha256, read_csv


def replay_runtime(config, modern):
    import torch
    torch.set_num_threads(config.get('threads', 2))
    cv2.setNumThreads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = config.get('device', 'cpu')
    available = (device != 'cuda' or torch.cuda.is_available()) and (device != 'mps' or torch.backends.mps.is_available())
    if not available:
        if modern:
            raise ValueError(f'Replay requires recorded device {device}; CPU fallback forbidden')
        device = 'cpu'
    return device


def validate_selection(output, selection):
    """Fail closed for v2 exports before any held-out replay or pixel access."""
    output = Path(output)
    selected = selection['selected']
    modern = ((output/'selection_locked.json').exists()
              or (output/'selection_locked.sha256').exists()
              or 'selection_locked_sha256' in selection
              or output.name == 'results_v2'
              or any('stem' in r['config'] for r in selected))
    if not modern:
        return None, selected
    from src.experiment import read_lock
    lock, digest = read_lock(output)
    if selection.get('selection_locked_sha256') != digest:
        raise ValueError('Selection is not bound to the immutable lock')
    configs = {(c['arm'],int(c['kernel']),float(c['clip'])) for c in lock['selected_configs']}
    if len(configs) != len(lock['selected_configs']) or len({c[0] for c in configs}) != len(configs):
        raise ValueError('Lock must contain one selected configuration per arm')
    expected = {(a,k,c,s) for a,k,c in configs for s in lock['final_seeds']}
    keys = [(r['config']['arm'],int(r['config']['kernel']),float(r['config']['clip']),r['config']['seed']) for r in selected]
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError('Selected arm/configuration/seed set differs from immutable lock')
    selected_by_id = {r['run_id']:r for r in selected}
    evaluated = selection.get('evaluated',[])
    evaluated_by_id = {r['run_id']:r for r in evaluated}
    if len(selected_by_id)!=len(selected) or len(evaluated_by_id)!=len(evaluated):
        raise ValueError('Duplicate selected/evaluated run ID')
    if not set(selected_by_id) <= set(evaluated_by_id):
        raise ValueError('Evaluated runs omit a selected final checkpoint')
    candidates = {r['run_id']:r for r in lock['candidates']}
    for record in selected+evaluated:
        cfg = record['config']
        if any(cfg.get(k)!=v for k,v in lock['recipe'].items()):
            raise ValueError('Run recipe differs from selection lock')
        ident = record['run_id']
        anchor = candidates.get(ident) or selected_by_id.get(ident)
        if anchor is None or any(record.get(k)!=anchor.get(k) for k in ('config','checkpoint_sha256')):
            raise ValueError('Evaluated checkpoint provenance differs from locked design')
        if ident in selected_by_id and any(record.get(k)!=selected_by_id[ident].get(k) for k in ('config','checkpoint_sha256')):
            raise ValueError('Selected/evaluated checkpoint disagreement')
    return lock, evaluated


def verify(output, replay=False):
    output = Path(output)
    manifest = {r['image_id']:r for r in read_csv('data/manifest.csv')}
    selection = json.loads((output/'selection.json').read_text())
    lock, runs = validate_selection(output, selection)
    modern = lock is not None
    if modern:
        expected_seeds = set(lock['final_seeds'])
    else:
        expected_seeds = {int(r['config']['seed']) for r in selection['selected']}
    selected = selection['selected']
    assert len(selected)==len({r['run_id'] for r in selected})
    for arm in {r['config']['arm'] for r in selected}:
        assert {r['config']['seed'] for r in selected if r['config']['arm']==arm}==expected_seeds
    lookup = {r['run_id']:r for r in runs}
    assert len(lookup)==len(runs)
    expected = set()
    for ident,run in lookup.items():
        cfg = run['config']
        assert file_sha256(output/'runs'/ident/'best.pt')==run['checkpoint_sha256'],ident
        assert file_sha256('data/manifest.csv')==cfg['manifest']
        expected.update((ident,i,r['split']) for i,r in manifest.items() if r['split'] in ('val','test'))
    rows = read_csv(output/'eval/per_image_metrics.csv')
    assert len(rows)==len(expected)
    masks = {}
    by_run = {}
    for row in rows:
        ident,split,run_id = row['image_id'],row['split'],row['run_id']
        expected.remove((run_id,ident,split))
        cfg = lookup[run_id]['config']
        meta = manifest[ident]
        assert all(meta[k]==row[k] for k in ('split','group_id','class_label'))
        assert row['arm']==cfg['arm'] and int(row['seed'])==cfg['seed']
        if modern:
            assert int(row['kernel'])==cfg['kernel'] and float(row['clip'])==cfg['clip']
        if ident not in masks:
            raw = cv2.imread(meta['mask_path'],cv2.IMREAD_GRAYSCALE)
            assert raw is not None
            masks[ident] = raw>0
        truth = masks[ident]
        mask = cv2.imread(row['pred_path'],cv2.IMREAD_UNCHANGED)
        assert mask is not None and mask.dtype==np.uint8 and mask.shape==truth.shape
        assert np.logical_or(mask==0,mask==255).all()
        pred = mask.astype(bool)
        tp,fp,fn = [np.count_nonzero(m) for m in (pred&truth,pred&~truth,~pred&truth)]
        fractions = [(2*tp,2*tp+fp+fn),(tp,tp+fp+fn),(tp,tp+fp),(tp,tp+fn)]
        for key,(a,b) in zip(('dice','iou','precision','recall'),fractions):
            assert abs(float(row[key])-a/max(1,b))<1e-10,(row['pred_path'],key)
        by_run.setdefault(run_id,[]).append(row)
    assert not expected
    replay_records = []
    if replay:
        import torch
        from src.model import UNet
        from src.data.dataset import Lesions,restore
        from src.experiment import evaluate
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        for ident,run in lookup.items():
            cfg = run['config']
            # Replay the actual first test batch on the recorded evaluation device;
            # batch shape is held fixed to avoid claiming cross-device bit identity.
            batch = [r for r in manifest.values() if r['split']=='test'][:cfg['batch']]
            data = Lesions(batch,*[cfg[k] for k in ('arm','kernel','clip','seed')])
            device = replay_runtime(cfg, modern)
            model = UNet(width=cfg.get('width',4),stem=cfg.get('stem',4),learned_input=cfg['arm']=='E4').to(device).eval()
            model.load_state_dict(torch.load(output/'runs'/ident/'best.pt',map_location=device,weights_only=True))
            images = torch.stack([data[i][0] for i in range(len(data))]).to(device)
            with torch.inference_mode():
                probs = model(images).sigmoid().cpu().numpy()[:,0]
            disagreements = []
            for i,p in enumerate(probs):
                geom,truth = data.native[i]
                actual = restore(p,geom,truth.shape)
                row = next(r for r in by_run[ident] if r['image_id']==batch[i]['image_id'])
                saved = cv2.imread(row['pred_path'],cv2.IMREAD_GRAYSCALE)>0
                fraction = float(np.mean(actual!=saved))
                assert fraction<.0001,(ident,row['image_id'],fraction,device)
                disagreements.append(fraction)
            replay_records.append(dict(run_id=ident,device=device,images=len(batch),max_differing_fraction=max(disagreements)))
    record = dict(rows=len(rows),png_metrics_verified=len(rows),
                  validation_images=sum(r['split']=='val' for r in manifest.values()),
                  test_images=sum(r['split']=='test' for r in manifest.values()),
                  selected_checkpoints=len(selected),evaluated_checkpoints=len(lookup),
                  final_seeds=sorted(expected_seeds),checkpoint_replays=len(replay_records),replays=replay_records)
    record['config_sha256'] = {run['run_id']:hashlib.sha256(json.dumps(run['config'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
                               for run in selection['candidates']+selected}
    print(json.dumps(record,indent=2))
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results'))
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    verify(args.output,args.replay)
