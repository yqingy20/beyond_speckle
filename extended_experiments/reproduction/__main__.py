"""Entry points for extended_experiments audits, tests and isolated reproduction."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
from .layout import stage

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    audit=sub.add_parser('verify',help='Hash/lock/checkpoint/GT-PNG metric audit; no model inference')
    audit.add_argument('--output',type=Path)
    create=sub.add_parser('stage',help='Restore original path layout in a fresh copy')
    create.add_argument('--variant',choices=['main','e4'],default='e4')
    create.add_argument('--destination',type=Path,required=True)
    for name in ('tests','replay','analyze'):
        item=sub.add_parser(name)
        if name!='tests':item.add_argument('--destination',type=Path)
        if name=='analyze':item.add_argument('--target',choices=['main','e4'],required=True)
    args=p.parse_args()
    if args.action=='verify':
        from .verify import verify
        result=verify(ROOT);text=json.dumps(result,indent=2)+'\n'
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open('x',encoding='utf-8') as stream:stream.write(text)
        print(text,end='');return
    if args.action=='tests':
        subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)
        return
    variant='main' if args.action=='analyze' and args.target=='main' else getattr(args,'variant','e4')
    if args.action=='replay':
        import torch
        if not torch.cuda.is_available():raise ValueError('CUDA replay requires the recorded CUDA environment; no CPU fallback')
    destination=args.destination or ROOT/'replication'/(args.action+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    work=stage(ROOT,destination,variant)
    if args.action=='stage':print(work);return
    q=work/'Qingyu';y=work/'Yishan'
    if args.action=='replay':
        commands=[(q,['-m','src.verify_results','--output','results_v2','--replay']),(q,['-m','src.verify_e4'])]
    elif args.target=='main':
        commands=[(q,['-m','src.analysis_v2','--output','results_v2','--yishan-root','../Yishan']),
                  (q,['-m','src.analysis.real_results_v2','--root','../Yishan','--model-results','.','--results-subdir','results_v2','--output','results/analysis_v2/real_results_v2'])]
    else:
        commands=[(q,['-m','src.analysis_e4']),(q,['-m','src.audit_analysis_e4']),(q,['-m','src.figures_e4'])]
    for cwd,arguments in commands:
        print('RUN',cwd.relative_to(work),*arguments,flush=True)
        subprocess.run([sys.executable,*arguments],cwd=cwd,check=True)
    print('Completed in fresh workspace:',work,flush=True)


if __name__=='__main__':main()
