"""Validation-only training stages followed by hash-locked held-out evaluation."""
import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data.audit import file_sha256, read_csv
from src.data.dataset import Lesions, restore
from src.model import UNet, objective, count_parameters


def atomic_replace(source, target):
    """Retry bounded Windows reader/scanner locks without changing saved bytes."""
    for attempt in range(50):
        try:
            Path(source).replace(target)
            return
        except PermissionError as error:
            if os.name != 'nt' or getattr(error, 'winerror', None) not in (5,32,33) or attempt == 49:
                raise
            if attempt == 0:
                print(f'Transient Windows file lock; retrying atomic replace: {target}', flush=True)
            time.sleep(.1)


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    atomic_replace(tmp, path)


def write_table(path, rows):
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_replace(tmp, path)


def canonical_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_lock(root, payload):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root/'selection_locked.json'
    sidecar = root/'selection_locked.sha256'
    if path.exists() or sidecar.exists():
        raise FileExistsError('A selection lock is immutable; choose a fresh output directory')
    value = dict(payload, payload_sha256=canonical_hash(payload))
    # Exclusive creation avoids accidentally replacing a previous lock.
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False)+'\n')
    digest = file_sha256(path)
    with sidecar.open('x') as stream:
        stream.write(digest+'  selection_locked.json\n')
    return digest


def read_lock(root):
    root = Path(root)
    path = root/'selection_locked.json'
    sidecar = root/'selection_locked.sha256'
    if not path.exists() or not sidecar.exists():
        raise ValueError('Test evaluation requires a completed selection lock and SHA256 sidecar')
    digest = file_sha256(path)
    if digest != sidecar.read_text().split()[0]:
        raise ValueError('Selection lock whole-file SHA256 mismatch')
    value = json.loads(path.read_text())
    payload = {k:v for k,v in value.items() if k != 'payload_sha256'}
    if value.get('payload_sha256') != canonical_hash(payload):
        raise ValueError('Selection lock canonical payload SHA256 mismatch')
    return value, digest


def scores(pred, truth):
    tp = np.count_nonzero(pred & truth)
    area, target = pred.sum(), truth.sum()
    return dict(dice=2*tp/max(1, area+target), iou=tp/max(1, area+target-tp),
                precision=tp/max(1, area), recall=tp/max(1, target))


def learning_rate(epoch, config):
    base, warmup = config['lr'], config.get('warmup', 0)
    if warmup and epoch <= warmup:
        return base * epoch/warmup
    if config.get('schedule', 'none') == 'none':
        return base
    return base*.5*(1+math.cos(math.pi*(epoch-warmup)/(config['epochs']-warmup)))


def should_stop(epoch, best_epoch, config):
    return epoch >= config.get('min_epochs', 0) and epoch-best_epoch >= config['patience']


@torch.inference_mode()
def evaluate(net, dataset, device, batch_size, prediction_dir=None, diagnostics=False):
    net.eval()
    result = []
    n_pixels, positive, prob_sum, maximum, loss_sum = 0, 0, 0., 0., 0.
    for images, targets in DataLoader(dataset, batch_size=batch_size):
        logits = net(images.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite validation logits')
        if diagnostics:
            loss_sum += objective(logits, targets.to(device)).item()*len(images)
        probability = logits.sigmoid().cpu().numpy()[:,0]
        for p in probability:
            i = len(result)
            geom, truth = dataset.native[i]
            pred = restore(p, geom, truth.shape)
            record = scores(pred, truth)
            if diagnostics:
                h,w,top,left = geom
                native = cv2.resize(p[top:top+h,left:left+w], truth.shape[::-1], interpolation=cv2.INTER_LINEAR)
                n_pixels += native.size
                positive += np.count_nonzero(native >= .5)
                prob_sum += float(native.sum(dtype=np.float64))
                maximum = max(maximum, float(native.max()))
            if prediction_dir is not None:
                prediction_dir.mkdir(parents=True, exist_ok=True)
                path = prediction_dir/(dataset.rows[i]['image_id']+'.png')
                if not cv2.imwrite(str(path), pred.astype(np.uint8)*255):
                    raise IOError(path)
                record['pred_path'] = path.as_posix()
            result.append(record)
    if diagnostics:
        return result, dict(val_loss=loss_sum/len(dataset), val_pos_frac=positive/n_pixels,
                            val_max_prob=maximum, val_mean_prob=prob_sum/n_pixels)
    return result


def fit(rows, config, folder, device):
    """No test dataset is instantiated; commit a completion record only after training."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder/'complete.json'
    if done.exists():
        saved = json.loads(done.read_text())
        if saved['config'] != config or saved['checkpoint_sha256'] != file_sha256(folder/'best.pt'):
            raise ValueError(f'Stale or altered run in {folder}; choose a fresh output directory')
        return saved
    if any(folder.iterdir()):
        raise FileExistsError(f'Interrupted run preserved at {folder}; choose a fresh output directory')
    seed = config['seed']
    torch.manual_seed(seed)
    net = UNet(width=config.get('width',4), learned_input=config['arm']=='E4', stem=config.get('stem',4)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=config['lr'], weight_decay=config.get('weight_decay',.01))
    kwargs = [config[k] for k in ('arm','kernel','clip','seed')]
    train = Lesions([r for r in rows if r['split']=='train'], *kwargs, training=True)
    val = Lesions([r for r in rows if r['split']=='val'], *kwargs)
    if not len(train) or not len(val):
        raise ValueError('Both train and validation subsets are required')
    loader = DataLoader(train, batch_size=config['batch'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    save_json(folder/'config.json', config)
    best, best_epoch, history = -1, 0, []
    for epoch in range(1, config['epochs']+1):
        start = time.monotonic()
        train.epoch = epoch
        net.train()
        rate = learning_rate(epoch, config)
        for group in opt.param_groups:
            group['lr'] = rate
        loss_sum, norm_sum, norm_max, batches = 0., 0., 0., 0
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}')
            loss.backward()
            # Returned norm is pre-clipping; infinity leaves all gradients unchanged.
            norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), config.get('grad_clip',0) or float('inf'), error_if_nonfinite=True).item())
            opt.step()
            loss_sum += loss.item()*len(x)
            norm_sum += norm
            norm_max = max(norm_max, norm)
            batches += 1
        metrics, detail = evaluate(net, val, device, config['batch'], diagnostics=True)
        score = float(np.mean([m['dice'] for m in metrics]))
        # Last augmented training batch is deliberately evaluated without another RNG draw.
        with torch.inference_mode():
            last = net(x).sigmoid()
            last_stats = dict(train_last_max_prob=float(last.max().item()), train_last_mean_prob=float(last.mean().item()),
                              train_last_pos_frac=float((last>=.5).float().mean().item()))
            if not torch.isfinite(last).all():
                raise FloatingPointError('Nonfinite last training batch probabilities')
        history.append(dict(epoch=epoch, loss=loss_sum/len(train), val_dice=score,
                            seconds=time.monotonic()-start, **detail, grad_norm=norm_sum/batches,
                            grad_norm_max=norm_max, lr=rate, nonfinite=False, **last_stats))
        write_table(folder/'history.csv', history)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(net.state_dict(), folder/'best.tmp')
            atomic_replace(folder/'best.tmp', folder/'best.pt')
        print(f'{folder.name} epoch={epoch} val={score:.6f} pos={detail["val_pos_frac"]:.5f} {history[-1]["seconds"]:.2f}s', flush=True)
        if should_stop(epoch, best_epoch, config):
            break
    record = dict(config=config, best_val=best, best_epoch=best_epoch, run_id=folder.name,
                  checkpoint_sha256=file_sha256(folder/'best.pt'), epochs_run=len(history),
                  training_seconds=sum(h['seconds'] for h in history), parameters=count_parameters(net))
    save_json(done, record)
    return record


def choose_candidates(records, seeds):
    grouped = {}
    for record in records:
        cfg = record['config']
        grouped.setdefault((cfg['arm'],cfg['kernel'],cfg['clip']), []).append(record)
    summaries, selected = [], {}
    for (arm,kernel,clip), runs in grouped.items():
        if sorted(r['config']['seed'] for r in runs) != sorted(seeds):
            raise ValueError('Each candidate must have exactly the declared selection seeds')
        row = dict(arm=arm,kernel=kernel,clip=clip, mean_best_val=float(np.mean([r['best_val'] for r in runs])),
                   sd_best_val=float(np.std([r['best_val'] for r in runs],ddof=1)) if len(runs)>1 else 0.)
        row.update({f'seed_{r["config"]["seed"]}_val':r['best_val'] for r in runs})
        summaries.append(row)
        if arm not in selected or row['mean_best_val'] > selected[arm]['mean_best_val']:
            selected[arm] = row
    winners = [{k:r[k] for k in ('arm','kernel','clip')} for r in selected.values()]
    return winners, summaries


def options(arms, grid=True):
    for arm in arms:
        kernels = [3,5] if grid and arm in ('E1','E3') else [3]
        clips = [2.,3.] if grid and arm in ('E2','E3') else [2.]
        for kernel,clip in itertools.product(kernels,clips):
            yield dict(arm=arm,kernel=kernel,clip=clip)


def run_id(config):
    return f'{config["arm"]}_k{config["kernel"]}_c{config["clip"]:g}_s{config["seed"]}'


def runtime(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    code = hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__), Path('src/model.py'), Path('src/data/dataset.py'), Path('src/data/preprocess.py')])).hexdigest()
    base = {k:getattr(args,k) for k in ('epochs','patience','batch','lr','weight_decay','stem','width','schedule','warmup','grad_clip','min_epochs','threads')}
    base.update(manifest=file_sha256('data/manifest.csv'), code=code, device=device,
                python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,opencv=cv2.__version__)
    return device, base


def append_log(root, message):
    with (root/'LOG.md').open('a') as stream:
        stream.write('\n'+message+'\n')


def verify_checkpoint_record(root, record):
    """Bind local completion and checkpoint bytes to their recorded provenance."""
    folder = Path(root)/'runs'/record['run_id']
    done, checkpoint = folder/'complete.json', folder/'best.pt'
    if (not done.is_file() or not checkpoint.is_file()
        or json.loads(done.read_text()) != record
        or file_sha256(checkpoint) != record['checkpoint_sha256']):
        raise ValueError(f'Locked checkpoint provenance mismatch: {record["run_id"]}')


def study(args):
    root = Path(args.output)
    if root.is_absolute() or '..' in root.parts:
        raise ValueError('Use a project-relative output path without traversal')
    if root == Path('results') or Path('results') in root.parents:
        raise ValueError('Original results are immutable; use a fresh result directory')
    if args.stage == 'final' and (root/'eval/per_image_metrics.csv').exists():
        raise FileExistsError('Final stage cannot replace provenance after evaluation')
    root.mkdir(parents=True, exist_ok=True)
    device, base = runtime(args)
    rows = read_csv('data/manifest.csv')
    seeds, select_seeds = parse_seeds(args.seeds), parse_seeds(args.select_seeds)
    arms = args.arms.split(',')
    if args.learned:
        arms.append('E4')
    if not set(arms)<=set(['E0','E1','E2','E3','E4']) or len(set(arms))!=len(arms):
        raise ValueError('Unknown or duplicate arm')
    if args.stage in ('pilot','grid'):
        if args.stage == 'grid' and (root/'selection_locked.json').exists():
            raise FileExistsError('Selection is already locked')
        runs = []
        active_seeds = seeds if args.stage=='pilot' else select_seeds
        for option in options(arms, args.grid if args.stage=='grid' else False):
            for seed in active_seeds:
                cfg = dict(base, **option, seed=seed)
                runs.append(fit(rows,cfg,root/'runs'/run_id(cfg),device))
        if args.stage == 'pilot':
            save_json(root/'pilot_summary.json',dict(recipe=base,runs=runs,seeds=seeds,test_inference=False))
            return
        chosen, summaries = choose_candidates(runs,select_seeds)
        digest = write_lock(root,dict(protocol_version=2,recipe=base,selection_seeds=select_seeds,
                                     final_seeds=seeds,candidates=runs,candidate_summary=summaries,selected_configs=chosen))
        write_table(root/'candidate_summary.csv', summaries)
        append_log(root, f'Grid completed; immutable selection lock SHA256 `{digest}`. No test inference has occurred.')
        print('SELECTION_LOCKED_SHA256',digest,flush=True)
        return
    lock,digest = read_lock(root)
    if lock['recipe'] != base:
        raise ValueError('Current recipe/code/environment differs from immutable grid lock')
    if seeds != lock['final_seeds']:
        raise ValueError('Final seed set differs from immutable selection lock')
    # Grid records are immutable scientific provenance, including selected runs.
    # Never retrain a missing grid checkpoint or accept a locally rewritten done.
    candidates = {r['run_id']:r for r in lock['candidates']}
    for record in lock['candidates']:
        verify_checkpoint_record(root, record)
    final_records = {}
    if args.stage == 'eval':
        selection_path = root/'selection.json'
        if not selection_path.is_file():
            raise ValueError('Final checkpoint provenance must exist before evaluation')
        final_selection = json.loads(selection_path.read_text())
        if final_selection.get('selection_locked_sha256') != digest or final_selection.get('candidates') != lock['candidates']:
            raise ValueError('Final checkpoint provenance differs from locked grid')
        final_records = {r['run_id']:r for r in final_selection['selected']}
        expected_count = len(lock['selected_configs'])*len(lock['final_seeds'])
        if len(final_records) != expected_count or len(final_selection['selected']) != expected_count:
            raise ValueError('Incomplete or duplicate final checkpoint provenance')
    chosen = []
    for option in lock['selected_configs']:
        for seed in lock['final_seeds']:
            cfg = dict(base,**option,seed=seed)
            folder = root/'runs'/run_id(cfg)
            if args.stage=='final':
                chosen.append(candidates[run_id(cfg)] if run_id(cfg) in candidates else fit(rows,cfg,folder,device))
            else:
                saved = final_records.get(run_id(cfg))
                if saved is None or saved['config'] != cfg:
                    raise ValueError('Final checkpoint/config provenance mismatch')
                verify_checkpoint_record(root, saved)
                chosen.append(saved)
    if args.stage=='final':
        save_json(root/'selection.json',dict(candidates=lock['candidates'],selected=chosen,evaluated=[],selection_locked_sha256=digest))
        append_log(root, f'Final stage complete: {len(chosen)} selected checkpoints; test inference remains deferred.')
        return
    evaluated = list({r['run_id']:r for r in ((lock['candidates'] if args.eval_all else [])+chosen)}.values())
    if (root/'eval/per_image_metrics.csv').exists():
        raise FileExistsError('Evaluation already exists; refusing to overwrite result files')
    # This entry is flushed before the first held-out dataset is instantiated.
    append_log(root, f'Beginning locked validation/test evaluation of {len(evaluated)} checkpoints. Lock SHA256 `{digest}`.')
    result = []
    for record in evaluated:
        read_lock(root)  # Detect lock tampering during a long export as well.
        cfg = record['config']
        path = root/'runs'/record['run_id']/'best.pt'
        if file_sha256(path)!=record['checkpoint_sha256']:
            raise ValueError('Checkpoint SHA256 mismatch before inference')
        net = UNet(width=cfg['width'],stem=cfg['stem'],learned_input=cfg['arm']=='E4').to(device)
        net.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        for split in ('val','test'):
            subset = [r for r in rows if r['split']==split]
            dataset = Lesions(subset,*[cfg[k] for k in ('arm','kernel','clip','seed')])
            prediction_dir = root/'eval/predictions'/record['run_id']/split
            for row,metric in zip(subset,evaluate(net,dataset,device,args.batch,prediction_dir)):
                meta = {k:row[k] for k in ('image_id','group_id','class_label','split')}
                result.append(dict(meta,arm=cfg['arm'],seed=cfg['seed'],run_id=record['run_id'],kernel=cfg['kernel'],clip=cfg['clip'],**metric))
        print('EXPORTED',record['run_id'],flush=True)
    write_table(root/'eval/per_image_metrics.csv',result)
    save_json(root/'selection.json',dict(candidates=lock['candidates'],selected=chosen,evaluated=evaluated,selection_locked_sha256=digest))
    append_log(root, f'Locked evaluation completed: {len(result)} image/run rows.')


def parse_seeds(text):
    result = [int(x) for x in text.split(',')]
    if not result or len(set(result))!=len(result) or min(result)<0:
        raise ValueError('Seeds must be distinct nonnegative integers')
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='results_v2')
    for name,default in [('epochs',10),('patience',4),('threads',2),('batch',16),('stem',4),('width',4),('warmup',0),('min-epochs',0)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',.003),('weight-decay',.01),('grad-clip',0.)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--schedule',choices=['none','cosine'],default='none')
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    p.add_argument('--grid',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--learned',action='store_true')
    p.add_argument('--seeds',default='0,1,2')
    p.add_argument('--select-seeds',default='0')
    p.add_argument('--arms',default='E0,E1,E2,E3')
    p.add_argument('--stage',choices=['pilot','grid','final','eval'],default='grid')
    p.add_argument('--eval-all',action='store_true')
    return p


if __name__=='__main__':
    p = parser()
    args = p.parse_args()
    if min(args.epochs,args.patience,args.threads,args.batch)<1 or min(args.warmup,args.min_epochs,args.grad_clip,args.weight_decay)<0 or args.lr<=0 or args.warmup>=args.epochs:
        p.error('Invalid budgets, optimizer or warmup settings')
    study(args)
