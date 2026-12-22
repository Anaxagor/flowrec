"""Train-only proposal anchors for either backbone, bound to verified cell inputs."""
from pathlib import Path
import json
import time

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import _write_json
from scripts.beauty_conditional.rt21_losses import dense_anchors
from scripts.beauty_conditional.rt22_anchors import HISTORY_KEYS
from scripts.beauty_conditional.train import EligibleTrie, _move, eligible_mask, teacher_scores, unique_history


@torch.inference_mode()
def load_or_prepare(inputs, dataset, backbone, root, kind, device, batch_size=32):
    from .models import decode
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    if kind not in ('self','sasrec'):
        raise ValueError(kind)
    path=root/f'{kind}.pt'
    side=path.with_suffix('.json')
    ds, collate=create_indexed_parts(inputs.dm,None)
    identity=dict(schema=1,dataset=dataset,backbone=backbone,kind=kind,split='train',rows=len(ds),
                  input_sha256=inputs.manifest_sha256,novelty_floor=.05,beam_width=100)
    keys=('sft_top','sft_joint_top') if kind=='self' else ('teacher_top','joint_top','sasrec_log_z')
    if side.exists():
        meta=json.loads(side.read_text())
        if meta['identity']!=identity or sha256_file(path)!=meta['sha256']:
            raise ValueError(f'Anchor provenance changed: {path}')
        bundle=torch.load(path,weights_only=True,map_location='cpu')
        if set(bundle)!=set(keys) or any(t.shape!=(len(ds),) for t in bundle.values()):
            raise ValueError('Invalid anchor bundle shape')
        return bundle,meta
    started=time.monotonic()
    model=(inputs.model if kind=='self' else inputs.teacher).to(device).eval()
    v=inputs.novelty.to(device)
    trie=EligibleTrie(inputs.tokens,device) if kind=='self' else None
    bundle={k:torch.empty(len(ds),dtype=torch.float64 if k=='sasrec_log_z' else torch.long) for k in keys}
    for rows in torch.arange(len(ds)).split(batch_size):
        batch=_move(collate(rows.tolist()),device)
        if not torch.equal(batch['example_indices'].cpu(),rows):
            raise ValueError('Training row order changed')
        hist=unique_history(batch)
        if kind=='self':
            ids,scores=decode(model,{k:batch[k] for k in HISTORY_KEYS},trie,decoder='beam',k=100,normalized=True)
            rank=(scores.double()+8*v[ids].double().clamp_min(.05).log()).argmax(1,keepdim=True)
            values=(ids[:,0],ids.gather(1,rank).flatten())
        else:
            scores=teacher_scores(model,batch)
            values=(*dense_anchors(scores,v[1:],hist),
                    scores.double().masked_fill(~eligible_mask(hist,len(v)-1),-torch.inf).logsumexp(1))
        for k,t in zip(keys,values):
            if k!='sasrec_log_z' and ((t[:,None]==hist).any() or (t<1).any() or (t>=len(v)).any()):
                raise ValueError('Ineligible shortlist anchor')
            if not torch.isfinite(t).all():
                raise ValueError('Nonfinite shortlist')
            bundle[k][rows]=t.cpu()
    tmp=path.with_suffix('.tmp')
    torch.save(bundle,tmp)
    tmp.replace(path)
    meta=dict(identity=identity,sha256=sha256_file(path),seconds=time.monotonic()-started)
    _write_json(side,meta)
    return bundle,meta
