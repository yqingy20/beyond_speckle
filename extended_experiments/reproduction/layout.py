"""Small, isolated workspaces using one delivered dataset and frozen feature inputs."""
import hashlib
import json
import os
from pathlib import Path
import shutil


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def resolve_member(root,relative):
    root=Path(root).resolve();relative=Path(relative)
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Paths must stay inside the package')
    path=(root/relative).resolve()
    if not path.is_relative_to(root):raise ValueError('Path escapes package')
    return path


def verify_inputs(root):
    root=Path(root)
    entries=json.loads((root/'MANIFEST_SHA256.json').read_text(encoding='utf-8'))
    for relative,expected in entries.items():
        path=resolve_member(root,relative)
        if not path.is_file() or sha(path)!=expected:raise ValueError('Retained file SHA256 mismatch: '+relative)
    return len(entries)


def _copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)


def _link_copy(source,target):
    try:os.link(source,target)
    except OSError:shutil.copyfile(source,target)
    return str(target)


def reference_inventory(root):
    """A scoped inventory of retained reference files, not the old workspace archive."""
    root=Path(root);entries={}
    for path in (root/'results_v2').rglob('*'):
        if path.is_file():entries['Qingyu/'+path.relative_to(root).as_posix()]=sha(path)
    for rel in ['src/experiment.py','src/data/dataset.py','src/data/preprocess.py','data/manifest.csv']:
        if (root/rel).exists():entries['Qingyu/'+rel]=sha(root/rel)
    for original,current in [('Yishan/src/analysis/features.py','src/analysis/features.py'),('Yishan/results/analysis/feature_bins_train.json','features/train_cutpoints.json'),('Yishan/data/manifest.csv','data/manifest.csv')]:
        if (root/current).exists():entries[original]=sha(root/current)
    return entries


def stage(root,destination,variant='e4'):
    root=Path(root).resolve();destination=Path(destination).resolve()
    if variant not in ('main','e4'):raise ValueError('variant must be main or e4')
    if destination.exists():raise FileExistsError(destination)
    if destination.is_relative_to(root) and not destination.is_relative_to(root/'replication'):raise ValueError('Stage only inside replication/ or outside extended_experiments')
    verify_inputs(root)
    destination.mkdir(parents=True,exist_ok=False);q=destination/'Qingyu';q.mkdir()
    for relative in ['src','data','results_v2','results_e4']:
        source=root/relative
        if source.exists():shutil.copytree(source,q/relative,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    if variant=='main':_copy(root/'protocol/main_model.py',q/'src/model.py')
    for relative in ['requirements.txt','requirements-data.txt','docs/TRAINING_HANDOFF.md']:
        if (root/relative).exists():_copy(root/relative,q/relative)
    if (root/'protocol/data_reference.png').exists():_copy(root/'protocol/data_reference.png',q/'results/inspection/preprocessing_train_examples.png')
    if (root/'protocol/training_environment.json').exists():_copy(root/'protocol/training_environment.json',destination/'verification/windows_environment_v2.json')
    if (root/'protocol/e4').exists():shutil.copytree(root/'protocol/e4',q/'results_e4/provenance')
    inventory=reference_inventory(root)
    target=q/'results_e4/provenance/PRE_E4_IMMUTABLE_FILES.json';target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(inventory,indent=2)+'\n')
    y=destination/'Yishan'
    if (q/'data').exists():
        y.mkdir();shutil.copytree(q/'data',y/'data',copy_function=_link_copy)
    aliases={'features/original_features.csv':['results/analysis_v2/original_features.csv','results/analysis_v2/features_e0_e3.csv'],
             'features/train_cutpoints.json':['results/analysis/feature_bins_train.json'],
             'features/supplementary_e0.csv':['results/analysis_v2/supplementary_scale_invariant/per_image_metrics.csv'],
             'features/representative_train_images.csv':['results/analysis_v2/representative_train_images.csv'],
             'src/analysis/features.py':['src/analysis/features.py']}
    for source,targets in aliases.items():
        if (root/source).exists():
            for target in targets:_copy(root/source,y/target)
    for seed in range(3):
        source=root/f'protocol/pilot/round3_seed{seed}_history.csv'
        if source.exists():_copy(source,q/f'results_pilot/windows_round3/runs/E0_k3_c2_s{seed}/history.csv')
    (destination/'EXTENDED_EXPERIMENTS_STAGING.json').write_text(json.dumps(dict(variant=variant,reference_scope='retained teacher package only',training_performed=False),indent=2)+'\n')
    return destination
