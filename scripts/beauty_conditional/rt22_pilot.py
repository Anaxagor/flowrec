"""One predeclared Beauty LOO Pilot 2.2 arm, including selection and final evaluation."""
import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import OMEGAS
from scripts.beauty_conditional.inputs import load_inputs
from scripts.beauty_conditional.pilot import read, validation_slice
from scripts.beauty_conditional.rt_model import evaluate_grid
from scripts.beauty_conditional.rt_pilot import SEED, atomic_checkpoint
from scripts.beauty_conditional.rt21_losses import load_rt21_shortlist
from scripts.beauty_conditional.rt22_losses import rt22_loss
from scripts.beauty_conditional.rt22_model import RT22Tiger
from scripts.beauty_conditional.train import EligibleTrie, _indices, _move, _sync, _write, selection

METHODS = ('vg_sas','vg_self','grpo_mix','snis_ce')


def run(args):
    device = torch.device('cuda')
    assert torch.cuda.device_count() == 1
    cfg = read(args.config)
    method = args.method
    if method == 'vg_self':
        from scripts.beauty_conditional.rt22_anchors import load_teacher_free_inputs, load_anchors
        inputs = load_teacher_free_inputs(cfg)
        joint, anchor_info = load_anchors(inputs, Path(args.anchors))
        teacher = None
    else:
        inputs = load_inputs(cfg)
        teacher, joint, anchor_info = load_rt21_shortlist(inputs, Path(args.shortlist))
    inputs.novelty = inputs.novelty.to(device)
    inputs.dm.cfg = replace(inputs.dm.cfg, eval_batch_size=512, test_batch_size=512,
                            num_workers=0, persistent_workers=False)
    root = Path(args.output)
    smoke = args.smoke
    dest = root / ('gpu_smoke' if smoke else 'training') / method
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(cfg['paths']['output_root'])/'manifest.json', root/'manifest.json')
    steps = 20 if smoke else 8000
    interval = steps if smoke else 4000
    torch.manual_seed(SEED)
    ref = inputs.model.to(device).eval().requires_grad_(False)
    model = RT22Tiger(ref).to(device).eval()
    trainable = list(model.conditioning_parameters())
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=.01)
    ds, collate = create_indexed_parts(inputs.dm, None)
    assert len(ds) == 131413 and len(joint) == len(ds)
    rng = torch.Generator(device=device).manual_seed(SEED)
    trie = EligibleTrie(inputs.tokens, device)
    val = validation_slice(inputs, 96, 96) if smoke else inputs.dm.val_dataloader()
    info = dict(method=method,seed=SEED,train_steps=steps,batch_size=32,group_size=8,rank=model.rank,
                adapter_lr=3e-4,base_lr=0,clipping=.5,weight_decay=.01,evaluation_seed=42,
                trainable_parameters=sum(p.numel() for p in trainable), normalized=True,smoke=smoke,
                input_manifest_sha256=inputs.manifest_sha256,anchor_provenance=anchor_info,
                target='log pi_SFT,eligible + 8*(1-omega)*log V', sft_weight=0,
                validation_interval=interval, selection='Beam HV; mean tail NDCG within 1e-4',
                evaluation_omegas=OMEGAS)
    _write(dest/'config.json',info)
    best = None
    train_s = val_s = 0.
    with (dest/'steps.jsonl').open('x',buffering=1) as log:
        for step, indices in enumerate(_indices(len(ds),32,steps,SEED),1):
            t = time.monotonic()
            batch = _move(collate(indices.tolist()),device)
            omega = torch.rand(len(indices),device=device,generator=rng)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = rt22_loss(model,ref,inputs,trie,batch,omega,method,
                                      teacher[indices].to(device) if teacher is not None else None,
                                      joint[indices].to(device))
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable,.5,error_if_nonfinite=True)
            optimizer.step()
            _sync(device)
            train_s += time.monotonic()-t
            if smoke or step==1 or step%100==0:
                row=dict(step=step,loss=loss.item(),gradient_norm=grad.item(),training_seconds=train_s,**metrics)
                log.write(json.dumps(row,allow_nan=False)+'\n')
                print(method,step,round(train_s,2),round(row['gradient_norm'],5),flush=True)
            if step%500==0 or step==steps:
                atomic_checkpoint(dest/'last.pt',model,step,method)
            if step%interval:
                continue
            start=time.monotonic()
            digest=sha256_file(dest/'last.pt')
            rows=evaluate_grid(inputs,model,val,run=method,split='validation',checkpoint=digest,
                               output_dir=dest/f'step-{step}',seed=42,normalized=True,decoders=('beam',))
            val_s+=time.monotonic()-start
            hv,tail=selection(rows)
            if best is None or hv>best['beam_hv']+.0001 or (abs(hv-best['beam_hv'])<=.0001
                    and (tail or 0,hv)>(best['beam_tail_ndcg'] or 0,best['beam_hv'])):
                shutil.copyfile(dest/'last.pt',dest/'best.tmp')
                (dest/'best.tmp').replace(dest/'best.pt')
                best=dict(best_step=step,beam_hv=hv,beam_tail_ndcg=tail,checkpoint_sha256=digest)
            _write(dest/'selected.json',best)
    assert sha256_file(dest/'best.pt')==best['checkpoint_sha256']
    _write(dest/'result.json',dict(**best,method=method,steps=steps,seed=SEED,training_seconds=train_s,
                                  validation_seconds=val_s))
    if smoke:
        return
    model.load_state_dict(torch.load(dest/'best.pt',map_location=device,weights_only=True)['model'])
    test=evaluate_grid(inputs,model,inputs.dm.test_dataloader(),run=method,split='test',
                       checkpoint=dest/'best.pt',output_dir=root/'test',normalized=True,seed=42)
    assert len(test)==12 and all(row['users']==22363 and row['checkpoint']==best['checkpoint_sha256'] for row in test)
    _write(dest/'complete.json',dict(**best,method=method,test_points=len(test),test_users=22363))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='inputs.json')
    p.add_argument('--output',required=True)
    p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--shortlist',default='shortlist')
    p.add_argument('--anchors',required=True)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
