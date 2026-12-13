"""Run the unchanged E4 stages against a fresh output root; never reuse an old approval."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def command(workspace,output,stage):
    relative=Path(output)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0] in {'results','results_v2','results_e4','data','src','tests','provenance','protocol','features'}:
        raise ValueError('Use a new project-relative output such as replication_e4')
    if stage not in ('plan','repro','train','eval'):raise ValueError('Invalid E4 stage')
    source=('import sys; from pathlib import Path; '
            'from src import experiment_e4 as experiment; '
            f'experiment.ROOT=Path({output!r}); '
            f'sys.argv=["extended_experiments-e4"]+{["--stage",stage]!r}; experiment.main()')
    return [sys.executable,'-c',source]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--output',default='replication_e4')
    p.add_argument('--stage',choices=['plan','repro','train','eval'],required=True)
    args=p.parse_args();invocation=command(args.workspace,args.output,args.stage)
    workspace=args.workspace.resolve();record=json.loads((workspace/'EXTENDED_EXPERIMENTS_STAGING.json').read_text())
    if record['variant']!='e4':raise ValueError('E4 training needs an e4-variant staged workspace')
    import torch
    if not torch.cuda.is_available():raise ValueError('CUDA required; archived results will not be replaced by a CPU run')
    q=workspace/'Qingyu';out=q/args.output
    if args.stage=='plan':
        if out.exists():raise FileExistsError(out)
        (out/'provenance').mkdir(parents=True)
        shutil.copyfile(q/'results_e4/provenance/PRE_E4_IMMUTABLE_FILES.json',out/'provenance/PRE_E4_IMMUTABLE_FILES.json')
        # No archived STOP, plan, lock, comparison or deviation approval is copied.
    subprocess.run(invocation,cwd=q,check=True)


if __name__=='__main__':main()
