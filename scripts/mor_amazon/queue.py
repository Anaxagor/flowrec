"""One sequential, resumable worker per dataset, with independent per-backbone rollout gates."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.beauty_conditional.evaluate import _write_json
from .gate import PRIMARY,cell_gate,read


def launch(root,dataset,bb,module,deadline,*args):
    if time.time() >= deadline:
        raise TimeoutError('Dataset budget deadline reached')
    cmd=[sys.executable,'-u','-m','scripts.mor_amazon.'+module,'--root',str(root),
         '--dataset',dataset,'--backbone',bb,*args]
    print(json.dumps(dict(time=time.time(),argv=cmd)),flush=True)
    subprocess.run(cmd,check=True,timeout=max(1,deadline-time.time()))


def queue(root,dataset,deadline):
    base=root/dataset
    base.mkdir(parents=True,exist_ok=True)
    with (base/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        eligible=[]
        failures={}
        for bb in ('tiger','gpt2'):
            cell=base/bb
            cell.mkdir(exist_ok=True)
            try:
                receipt = read(cell/'preflight.json') if (cell/'preflight.json').exists() else {}
                if not receipt.get('passed') or receipt.get('archive_recipe', {}).get('normalized') is not True:
                    launch(root,dataset,bb,'preflight',deadline)
                launch(root,dataset,bb,'train',deadline,'--method',PRIMARY,'--seed','42')
                if not (cell/'controls/beam-complete.json').is_file():
                    launch(root,dataset,bb,'controls',deadline)
                gate=cell_gate(root,dataset,bb)
                _write_json(cell/'stage0.json',gate)
                if gate['passed']:
                    eligible.append(bb)
            except (subprocess.CalledProcessError,ValueError) as e:
                failures[bb]=str(e)
                _write_json(cell/'stage-error.json',dict(error=str(e),at=time.time()))
        for seed in (42,43,44):
            for method in (PRIMARY,'M2_vargrad_sastilt','M3a_grpo','M3b_soft_grpo','M4_snis_ce',
                           'F_w0','F_w05','F_w1','soup'):
                for bb in tuple(eligible):
                    if (method==PRIMARY and seed==42) or ((method.startswith('F_') or method=='soup') and (dataset,bb)!=('beauty','tiger')):
                        continue
                    try:
                        launch(root,dataset,bb,'train',deadline,'--method',method,'--seed',str(seed))
                    except subprocess.CalledProcessError as e:
                        failures[bb]=str(e)
                        eligible.remove(bb)
        for bb in ('tiger','gpt2'):
            cell=base/bb
            if (cell/'controls/beam-complete.json').is_file() and not (cell/'controls/exact-complete.json').is_file():
                launch(root,dataset,bb,'controls',deadline,'--exact')
            if (cell/'preflight.json').is_file():
                launch(root,dataset,bb,'latency',deadline)
        _write_json(base/'queue-ended.json',dict(failures=failures,ended_at=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--dataset',required=True,choices=('beauty','instruments'))
    p.add_argument('--deadline',required=True,type=int,help='absolute Unix time before provider Stop')
    args=p.parse_args()
    queue(args.root.resolve(),args.dataset,args.deadline)
