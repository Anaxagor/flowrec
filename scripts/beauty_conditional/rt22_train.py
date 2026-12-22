"""Train one exact 8,000-update cell of the full-backbone Beauty RT22 sweep."""
import argparse
from dataclasses import replace
from pathlib import Path
import shutil
import time

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from .evaluate import OMEGAS
from .inputs import load_inputs, read_json
from .rt22_anchors import load_teacher_free_inputs
from .rt22_shortlist import load_bundle
from .rt22_losses import full_backbone_loss
from .rt22_model import RT22ConditionalTiger
from .rt_model import evaluate_grid
from .rt_balanced import sample_preferences
from .train import EligibleTrie, _indices, _move, _sync, _write, selection

RUNS = {
    'R1_vargrad_bal': ('vargrad_sasrec', False, 0.),
    'R2_vargrad_head': ('vargrad_sasrec', True, 0.),
    'R3_vargrad_self': ('vargrad_self', True, 0.),
    'R4_vargrad_sastilt': ('vargrad_sasrec', True, .5),
    'R5_grpo_head': ('grpo_onpolicy', True, 0.),
    'R6_snis_ce_head': ('snis_ce', True, 0.),
}
SEED, BATCH, STEPS, INTERVAL = 43, 32, 8000, 2000


def module_norm(parameters):
    squares = [p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]
    return torch.stack(squares).sum().sqrt().item() if squares else 0.


def optimizer_groups(model):
    conditioner = list(model.conditioning_parameters())
    adapter_ids = {id(p) for p in conditioner}
    backbone = [p for p in model.base.parameters() if id(p) not in adapter_ids]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if set(map(id, backbone)) | adapter_ids != expected or not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError('Full-backbone parameter groups do not match model')
    return backbone, conditioner


@torch.no_grad()
def condition_norms(model):
    with model.decoder_condition(0.):
        from .rt_model import _active_condition
        state = _active_condition.get()
        bias = state[1].norm().item()
        if not model.head_conditioning:
            return bias, 0.
        gamma, beta, gate = state[2]
        head = model.model.lm_head
        matrix = (head.up.weight * gate.squeeze(0)) @ head.down.weight
        return bias, torch.cat((gamma.flatten(), beta.flatten(), matrix.flatten())).norm().item()


def save_checkpoint(path, model, step):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), step=step, seed=SEED), tmp)
    tmp.replace(path)


def run(config_path, root, shortlist, name):
    import json
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one CUDA GPU')
    device = torch.device('cuda')
    spec, head, tilt = RUNS[name]
    config = read_json(config_path)
    config['input_batching'] = dict(eval_batch_size=512,test_batch_size=512)
    inputs = (load_teacher_free_inputs if spec == 'vargrad_self' else load_inputs)(config)
    inputs.dm.cfg = replace(inputs.dm.cfg,num_workers=0,persistent_workers=False)
    bundle, provenance = load_bundle(inputs,shortlist,'self' if spec=='vargrad_self' else 'sasrec')
    if tilt:
        inputs.teacher.to(device).eval().requires_grad_(False)
    inputs.novelty = inputs.novelty.to(device)
    ref = inputs.model.to(device).eval().requires_grad_(False)
    torch.manual_seed(SEED)
    model = RT22ConditionalTiger(ref,head_conditioning=head).eval()
    # Architecture initialization uses a different number of RNG draws in R1.
    # Reset here so the initial policy and exploratory draws have the same seed.
    torch.manual_seed(SEED)
    backbone, conditioner = optimizer_groups(model)
    if sum(p.numel() for p in backbone) != sum(p.numel() for p in ref.parameters()):
        raise RuntimeError('Original backbone is not fully covered')
    opt = torch.optim.AdamW([dict(params=backbone,lr=5e-5),dict(params=conditioner,lr=3e-4)],weight_decay=.01)
    ds, collate = create_indexed_parts(inputs.dm,None)
    rng = torch.Generator(device=device).manual_seed(SEED)
    trie = EligibleTrie(inputs.tokens,device)
    dest = root/'training'/name
    dest.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(config['paths']['output_root'])/'manifest.json',root/'manifest.json')
    _write(dest/'config.json',dict(run=name,method=spec,head_conditioning=head,sasrec_tilt=tilt,
        seed=SEED,batch_size=BATCH,group_size=8,train_steps=STEPS,validation_interval=INTERVAL,
        evaluation_omegas=OMEGAS,evaluation_seed=42,base_lr=5e-5,conditioning_lr=3e-4,weight_decay=.01,
        grad_clip=.5,sft_weight=0,normalized=True,dropout=False,novelty_floor=.05,anchor_provenance=provenance,
        input_manifest_sha256=inputs.manifest_sha256, backbone_parameters=sum(p.numel() for p in backbone),
        training_selection='validation Beam-10 HV; mean Tail NDCG within 1e-4'))
    evaluated = []
    train_time = eval_time = 0.
    with (dest/'steps.jsonl').open('x', buffering=1) as log:
        for step, indices in enumerate(_indices(len(ds),BATCH,STEPS,SEED),1):
            start = time.monotonic()
            batch = _move(collate(indices.tolist()),device)
            omega = sample_preferences(len(indices),device,rng)
            opt.zero_grad(set_to_none=True)
            loss, metrics = full_backbone_loss(model,ref,inputs,trie,batch,omega,spec,
                {k:v[indices].to(device) for k,v in bundle.items()},tilt)
            loss.backward()
            log_step = step == 1 or step%50 == 0 or step == STEPS
            cond_grad = module_norm(conditioner) if log_step else None
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            _sync(device)
            train_time += time.monotonic()-start
            if log_step:
                bias_norm, head_norm = condition_norms(model)
                row = dict(step=step,loss=loss.item(),grad_norm=grad.item(),cond_grad_norm=cond_grad,
                           block_bias_l2_at_w0=bias_norm,lm_head_mod_l2_at_w0=head_norm,
                           training_seconds=train_time,**metrics)
                log.write(json.dumps(row,allow_nan=False)+'\n')
                print(name,step,round(row['loss'],6),round(train_time,2),flush=True)
            if step == 1 or step%500 == 0:
                save_checkpoint(dest/'last.pt',model,step)
            if step%INTERVAL:
                continue
            start = time.monotonic()
            digest = sha256_file(dest/'last.pt')
            rows = evaluate_grid(inputs,model,inputs.dm.val_dataloader(),run=name,split='validation',
                checkpoint=digest,output_dir=dest/f'step-{step}',normalized=True,decoders=('beam',))
            if len(rows) != len(OMEGAS) or any(row['users'] != 22363 for row in rows):
                raise RuntimeError('Incomplete validation grid')
            eval_time += time.monotonic()-start
            hv, tail = selection(rows)
            current = dict(best_step=step,beam_hv=hv,beam_tail_ndcg=tail,checkpoint_sha256=digest)
            _write(dest/f'validation-{step}.json',current)
            shutil.copyfile(dest/'last.pt',dest/f'checkpoint-{step}.pt')
            evaluated.append(current)
            maximum = max(r['beam_hv'] for r in evaluated)
            best = max((r for r in evaluated if r['beam_hv'] >= maximum - .0001),
                       key=lambda r:(r['beam_tail_ndcg'] or 0,r['beam_hv'],-r['best_step']))
            shutil.copyfile(dest/f"checkpoint-{best['best_step']}.pt",dest/'best.tmp')
            (dest/'best.tmp').replace(dest/'best.pt')
            _write(dest/'selection.json',best)
    path = dest/'best.pt'
    if sha256_file(path) != best['checkpoint_sha256']:
        raise RuntimeError('Selected checkpoint hash changed')
    model.load_state_dict(torch.load(path,weights_only=True,map_location=device)['model'])
    for split, data in [('validation',inputs.dm.val_dataloader()),('test',inputs.dm.test_dataloader())]:
        rows = evaluate_grid(inputs,model,data,run=name,split=split,checkpoint=path,
                             output_dir=root/'selected',normalized=True)
        if len(rows) != 2*len(OMEGAS) or any(row['users']!=22363 for row in rows):
            raise RuntimeError(f'Incomplete final {split} grid')
    _write(dest/'complete.json',dict(**best,run=name,steps=STEPS,training_seconds=train_time,
                                   validation_seconds=eval_time,test_users=22363,test_points=12))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--shortlist',required=True,type=Path)
    p.add_argument('--run',choices=RUNS,required=True)
    a = p.parse_args()
    run(a.config,a.output,a.shortlist,a.run)
