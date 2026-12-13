"""Preregistered E4-only stages; existing v2 results and training paths are immutable."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time
import traceback

import cv2
import numpy as np
import torch

from src import experiment as exp
from src.data.dataset import Lesions
from src.model import UNet, count_parameters

ROOT = Path('results_e4')
SEEDS = [0, 1, 2, 3, 4]


def log(message):
    exp.append_log(ROOT, f'{datetime.now(timezone.utc).isoformat()} {message}')


def write_registered(path, value):
    path = Path(path)
    sidecar = path.with_suffix('.sha256')
    if path.exists() or sidecar.exists():
        raise FileExistsError(f'Immutable registration exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    digest = exp.file_sha256(path)
    with sidecar.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(digest + '  ' + path.name + '\n')
    return digest


def read_registered(path):
    path = Path(path)
    digest = exp.file_sha256(path)
    if path.with_suffix('.sha256').read_text().split()[0] != digest:
        raise ValueError(f'Immutable registration hash mismatch: {path}')
    return json.loads(path.read_text(encoding='utf-8')), digest


def source_hashes():
    names = ['src/experiment.py','src/model.py','src/data/dataset.py','src/data/preprocess.py','src/experiment_e4.py']
    return {name:exp.file_sha256(name) for name in names}


def code_hash():
    return hashlib.sha256(b''.join(Path(p).read_bytes() for p in source_hashes())).hexdigest()


def check_protected():
    before = json.loads((ROOT/'provenance/PRE_E4_IMMUTABLE_FILES.json').read_text(encoding='utf-8'))
    for name, expected in before.items():
        if exp.file_sha256(Path('..')/name) != expected:
            raise ValueError(f'Protected v2/data/source changed: {name}')
    return len(before)


def configure():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise ValueError('E4 requires CUDA; no CPU fallback')


def environment():
    packages = {d.metadata['Name'].lower():d.version for d in importlib.metadata.distributions()}
    previous = json.loads(Path('../verification/windows_environment_v2.json').read_text(encoding='utf-8'))
    if packages != previous['packages']:
        raise ValueError('Installed package versions differ from the recorded v2 environment')
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=15).strip()
    gpu = dict(name=props.name,memory_bytes=props.total_memory,capability=list(torch.cuda.get_device_capability(0)),driver=driver)
    if gpu != previous['gpu'] or platform.python_version() != previous['python']:
        raise ValueError('Reproduction hardware/Python differs from recorded v2')
    return dict(packages=packages,python=platform.python_version(),gpu=gpu,torch_cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),cudnn_deterministic=True,cudnn_benchmark=False,threads=2)


def register_plan():
    checked = check_protected()
    reference, reference_sha = exp.read_lock(Path('results_v2'))
    recipe = reference['recipe']
    if recipe['manifest'] != exp.file_sha256('data/manifest.csv') or recipe['manifest'] != 'aa615b2ceddd19813552f9c603ddad1849d70e6260a986db8c78795f1305fef3':
        raise ValueError('Frozen manifest differs')
    env = environment()
    exp.save_json(ROOT/'provenance/environment_e4.json',env)
    model = UNet(width=16,stem=1,learned_input=True)
    plan = dict(protocol='E4 supplement, one fixed configuration, no search or selection',created_utc=datetime.now(timezone.utc).isoformat(),
                research_question='What transformation does an end-to-end learnable residual frontend acquire, and how does E4 compare with original-input E0?',
                architecture=dict(front='Conv2d(1,4,3,padding=1)->ReLU->Conv2d(4,1,3,padding=1)',
                                  connection='x + front(x)',order='U-Net enc/dec/head constructed before front',
                                  initialization='last frontend weight and bias exactly zero; E0 backbone/initial prediction matched',
                                  parameters=count_parameters(model),added_parameters=77),
                recipe=recipe,reference_selection_sha256=reference_sha,current_code_sha256=code_hash(),
                source_sha256=source_hashes(),environment_sha256=exp.file_sha256(ROOT/'provenance/environment_e4.json'),
                seeds=SEEDS,final_seeds=SEEDS,selection='none; every declared seed is reported',
                primary_comparison='E4-E0',secondary_comparisons=['E4-E1','E4-E2','E4-E3'],
                harmonized_comparisons=['E1-E0','E2-E0','E3-E0'],
                intervals=dict(primary='independent resampling with replacement of image and matched-seed axes; mean of sampled delta matrix',
                               bootstrap='5000 repetitions, RNG20261203; percentile 95%; sorted image_id and seeds',
                               sensitivities=['seed-averaged independent-image bootstrap','paired-seed Student t, df4'],
                               subsets=['all','benign','malignant'],splits=['val','test']),
                reproduction=dict(seed=0,epoch_cap=5,schedule_horizon=150,
                                  gate='max absolute native validation Dice difference <=0.001 across all first5 epochs',
                                  diagnostics='all numeric history fields compared, excluding seconds from scientific gating; no rows omitted'),
                failure_policy='Retain every scientific failure with its actual score; no rerun, deletion or seed replacement. Stop after a second all-background or terminal-collapse run.',
                collapse_definition='all recorded epochs empty, or final >=patience consecutive empty validation epochs after a nonempty epoch; transient warmup empties listed separately',
                frontend_analysis=dict(cohort=615,ratio='L2(front(x))/L2(x) on valid letterbox rectangle only',
                                       descriptors='existing learned_stem1 frozen feature API; nearest-even uint8 of clipped255*(x+front(x)); original mask support; clipping/missingness reported',
                                       representative_images='original representative_train_images.csv low/medium/high, unchanged',
                                       visualization='all5 seeds, shared symmetric residual colorbar; first4 3x3 kernels'),
                reporting='Report regardless of outcome; no structure/recipe modification using test results',
                test_inference_before_plan_or_lock=False,protected_files_checked=checked)
    digest = write_registered(ROOT/'E4_PLAN.json',plan)
    log(f'Preregistered E4_PLAN whole-file SHA256 `{digest}`; original recipe copied verbatim; effective config records the truthful new code hash. Added77 parameters (487790 total). No GPU training/test inference yet.')
    print('E4_PLAN_SHA256',digest,flush=True)


def validate_plan():
    plan,digest = read_registered(ROOT/'E4_PLAN.json')
    if plan['source_sha256'] != source_hashes() or plan['current_code_sha256'] != code_hash():
        raise ValueError('Training source differs from preregistered code')
    if plan['seeds'] != SEEDS or plan['recipe'] != exp.read_lock(Path('results_v2'))[0]['recipe']:
        raise ValueError('Preregistered seeds/recipe differ')
    if exp.file_sha256(ROOT/'provenance/environment_e4.json') != plan['environment_sha256']:
        raise ValueError('Preregistered environment file hash differs')
    if environment() != json.loads((ROOT/'provenance/environment_e4.json').read_text()):
        raise ValueError('Preregistered environment differs')
    check_protected()
    return plan,digest


def config(plan,digest,arm,seed):
    return dict(plan['recipe'],code=plan['current_code_sha256'],source_recipe_code=plan['recipe']['code'],
                e4_plan_sha256=digest,arm=arm,kernel=3,clip=2.,seed=seed)


def compare_reproduction(reference,current):
    if len(reference) != 5 or len(current) != 5:
        raise ValueError('Reproduction comparison needs exactly five epochs')
    differences = []
    for old,new in zip(reference,current):
        if int(old['epoch']) != int(new['epoch']):
            raise ValueError('Reproduction epoch pairing differs')
        row = dict(epoch=int(old['epoch']))
        for key in old:
            if key in ('epoch','nonfinite') or key not in new:
                continue
            row[key+'_reference'] = float(old[key])
            row[key+'_current'] = float(new[key])
            row[key+'_difference'] = float(new[key])-float(old[key])
        differences.append(row)
    maximum = max(abs(row['val_dice_difference']) for row in differences)
    return dict(passed=maximum<=.001,max_abs_val_dice_difference=maximum,threshold=.001,
                differences=differences,seconds_excluded_from_gate=True)


def reproduce(plan,digest):
    cfg = config(plan,digest,'E0',0)
    cfg.update(purpose='five-epoch pre-E4 reproduction gate',repro_epoch_cap=5)
    original_stop = exp.should_stop
    try:
        # The recorded max budget stays150, preserving the original cosine LR.
        exp.should_stop = lambda epoch,best,settings: epoch >= 5
        exp.fit(exp.read_csv('data/manifest.csv'),cfg,ROOT/'repro_check','cuda')
    finally:
        exp.should_stop = original_stop
    current = exp.read_csv(ROOT/'repro_check/history.csv')
    reference = exp.read_csv('results_v2/runs/E0_k3_c2_s0/history.csv')[:5]
    comparison = compare_reproduction(reference,current)
    exp.write_table(ROOT/'repro_check/comparison.csv',comparison.pop('differences'))
    exp.save_json(ROOT/'repro_check/comparison.json',comparison)
    log(f'Five-epoch E0 reproduction: {comparison}; source first5 rows and every field difference in repro_check/comparison.csv. Full150-epoch schedule retained.')
    if not comparison['passed']:
        exp.save_json(ROOT/'STOP.json',dict(reason='E0 five-epoch GPU reproduction exceeded preregistered0.001',comparison=comparison,E4_runs_started=0,test_inference=False))
        raise RuntimeError('STOP: E0 GPU reproduction differs more than0.001; no E4 training or test inference authorized past this gate')


def stability(folder):
    rows = exp.read_csv(folder/'history.csv')
    empty = [float(row['val_pos_frac']) == 0. for row in rows]
    trailing = 0
    for value in reversed(empty):
        if not value: break
        trailing += 1
    return dict(all_background=all(empty),terminal_collapse=not all(empty) and trailing>=30,
                empty_epochs=[int(row['epoch']) for row,value in zip(rows,empty) if value],trailing_empty_epochs=trailing)


def train(plan,digest):
    if not reproduction_allows_training(ROOT,plan):
        raise ValueError('E0 reproduction gate did not pass; no E4 training')
    if (ROOT/'E4_LOCK.json').exists():
        raise FileExistsError('E4 already locked; no further training')
    records,flags = [],[]
    rows = exp.read_csv('data/manifest.csv')
    for seed in SEEDS:
        folder = ROOT/'runs'/f'E4_s{seed}'
        records.append(exp.fit(rows,config(plan,digest,'E4',seed),folder,'cuda'))
        flag = dict(seed=seed,**stability(folder)); flags.append(flag)
        log(f'Completed E4_s{seed}, actualbest={records[-1]["best_val"]}, bestepoch={records[-1]["best_epoch"]}; stability={flag}. No failed run replaced.')
        if sum(f['all_background'] or f['terminal_collapse'] for f in flags)>=2:
            exp.save_json(ROOT/'STOP.json',dict(reason='At least two collapsed runs',runs=records,stability=flags,test_inference=False))
            raise RuntimeError('STOP: at least two E4 runs collapsed; evidence retained')
    lock = dict(plan_sha256=digest,seeds=SEEDS,runs=records,stability=flags,selection='none',test_inference=False)
    locked_sha = write_registered(ROOT/'E4_LOCK.json',lock)
    log(f'All5 E4 runs complete, immutable E4_LOCK whole-file SHA256 `{locked_sha}`. No test inference yet.')
    print('E4_LOCK_SHA256',locked_sha,flush=True)


def reproduction_allows_training(output,plan):
    output=Path(output)
    comparison=output/'repro_check/comparison.json'
    if not comparison.is_file(): return False
    stop=output/'STOP.json'
    if not stop.exists(): return bool(json.loads(comparison.read_text()).get('passed'))
    if json.loads(stop.read_text()).get('reason') != 'E0 five-epoch GPU reproduction exceeded preregistered0.001':
        return False
    deviation=plan.get('reproduction_deviation',{})
    approval_path=output/'provenance/reproduction_deviation_approval.json'
    if not deviation.get('user_approved') or not approval_path.is_file(): return False
    if exp.file_sha256(approval_path) != deviation.get('approval_sha256'): return False
    approval=json.loads(approval_path.read_text())
    return (approval.get('user_approved') is True
            and approval.get('previous_plan_sha256')==deviation.get('previous_plan_sha256')
            and approval.get('original_stop_sha256')==exp.file_sha256(stop)
            and approval.get('reproduction_comparison_sha256')==exp.file_sha256(comparison))


def require_evaluation_lock(output):
    output = Path(output)
    plan,plan_sha = read_registered(output/'E4_PLAN.json')
    lock,lock_sha = read_registered(output/'E4_LOCK.json')
    if len(lock.get('runs',[])) != 5 or sorted(r['config']['seed'] for r in lock['runs']) != SEEDS:
        raise ValueError('Evaluation requires all five completed planned checkpoints')
    stop_is_blocking=(output/'STOP.json').exists() and not reproduction_allows_training(output,plan)
    if lock['plan_sha256'] != plan_sha or lock['seeds'] != SEEDS or stop_is_blocking:
        raise ValueError('Evaluation plan/lock/stop provenance differs')
    for record in lock['runs']:
        seed = record['config']['seed']
        if record['config'] != config(plan,plan_sha,'E4',seed) or record['run_id'] != f'E4_s{seed}':
            raise ValueError('Evaluation full config or run ID differs from the preregistered E4 run')
        folder = output/'runs'/record['run_id']
        if json.loads((folder/'complete.json').read_text()) != record or exp.file_sha256(folder/'best.pt') != record['checkpoint_sha256']:
            raise ValueError('Evaluation checkpoint/completion provenance differs')
        if record['config']['e4_plan_sha256'] != plan_sha or record['config']['code'] != plan['current_code_sha256']:
            raise ValueError('Evaluation checkpoint plan/code differs')
    return lock,lock_sha


def evaluate():
    lock,digest = require_evaluation_lock(ROOT)
    if (ROOT/'eval/per_image_metrics.csv').exists():
        raise FileExistsError('E4 evaluation already exists')
    log(f'Beginning val/test inference only after E4_LOCK SHA256 `{digest}` verified. No configuration selection.')
    rows = exp.read_csv('data/manifest.csv'); result=[]
    for record in lock['runs']:
        require_evaluation_lock(ROOT)
        cfg = record['config']; net = UNet(width=cfg['width'],stem=cfg['stem'],learned_input=True).to('cuda')
        net.load_state_dict(torch.load(ROOT/'runs'/record['run_id']/'best.pt',map_location='cuda',weights_only=True))
        for split in ('val','test'):
            subset = [row for row in rows if row['split']==split]
            dataset = Lesions(subset,'E4',3,2.,cfg['seed'])
            predicted = exp.evaluate(net,dataset,'cuda',cfg['batch'],ROOT/'eval/predictions'/record['run_id']/split)
            for row,metric in zip(subset,predicted):
                result.append(dict({key:row[key] for key in ('image_id','group_id','class_label','split')},
                                   arm='E4',kernel=3,clip=2.,seed=cfg['seed'],run_id=record['run_id'],**metric))
        print('EXPORTED',record['run_id'],flush=True)
    if len(result)!=925: raise ValueError('E4 evaluation row count differs')
    exp.write_table(ROOT/'eval/per_image_metrics.csv',result)
    log('Exported925 native val/test prediction rows (93val+92test per model).')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['plan','repro','train','eval'],required=True)
    args = parser.parse_args(); configure()
    resource = ROOT/'provenance'/f'{args.stage}_resources.json'
    if resource.exists(): raise FileExistsError('Permanent stage evidence exists; do not overwrite/retrain')
    start,cpu = time.monotonic(),time.process_time()
    torch.cuda.reset_peak_memory_stats(); status='failed'; error=None
    try:
        if args.stage=='plan': register_plan()
        else:
            plan,digest = validate_plan()
            if args.stage=='repro': reproduce(plan,digest)
            elif args.stage=='train': train(plan,digest)
            elif args.stage=='eval': evaluate()
        status='completed'
    except BaseException:
        error=traceback.format_exc()
        raise
    finally:
        torch.cuda.synchronize()
        record=dict(stage=args.stage,status=status,wall_seconds=time.monotonic()-start,
                    process_cpu_seconds=time.process_time()-cpu,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),ended_utc=datetime.now(timezone.utc).isoformat())
        if error: record['error']=error
        exp.save_json(resource,record)
        log(f'Stage {args.stage}: {status}; wall={record["wall_seconds"]:.4f}s CPU={record["process_cpu_seconds"]:.4f}s; CUDA peakallocated={record["peak_allocated_bytes"]} reserved={record["peak_reserved_bytes"]}.')


if __name__=='__main__':
    main()
