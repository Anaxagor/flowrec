"""Authenticated training-row anchor bundles for the full-backbone RT22 matrix."""
import argparse
from pathlib import Path
import time

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from .evaluate import SIDTrie, decode
from .inputs import load_inputs, read_json
from .rt21_losses import dense_anchors, load_rt21_shortlist
from .rt22_anchors import HISTORY_KEYS, SFT_SHA, load_teacher_free_inputs, train_digest
from .train import _move, _write, eligible_mask, teacher_scores, unique_history

SCHEMA = 'beauty_rt22_full_backbone_anchors_v1'
KEYS = {'sasrec': ('teacher_top', 'joint_top', 'sasrec_log_z'),
        'self': ('sft_top', 'sft_joint_top')}


def identity(inputs, kind):
    return dict(schema=SCHEMA, kind=kind, split='train', prepared_rows=len(inputs.dm.train_dataset),
                catalog_size=len(inputs.tokens), input_manifest_sha256=inputs.manifest_sha256,
                ordered_train_examples_sha256=train_digest(inputs.dm), tiger_sha256=SFT_SHA,
                beam_width=100 if kind=='self' else None,
                novelty_floor=.05 if kind=='self' else None)


def load_bundle(inputs, root, kind):
    root = Path(root)
    path = root / f'{kind}.pt'
    meta = read_json(path.with_suffix('.json'))
    expected = identity(inputs, kind)
    if any(meta.get(k) != v for k,v in expected.items()) or sha256_file(path) != meta.get('sha256'):
        raise ValueError(f'Incompatible {kind} shortlist')
    saved = torch.load(path, weights_only=True, map_location='cpu')
    if saved['identity'] != expected or set(saved['values']) != set(KEYS[kind]):
        raise ValueError('Shortlist payload metadata differs')
    for k,v in saved['values'].items():
        if v.shape != (expected['prepared_rows'],):
            raise ValueError(f'Invalid rows for {k}')
        if k == 'sasrec_log_z':
            if v.dtype != torch.float64 or not torch.isfinite(v).all():
                raise ValueError('Invalid SASRec normalizers')
        elif v.dtype != torch.long or not ((v >= 1) & (v <= expected['catalog_size'])).all():
            raise ValueError(f'Invalid item IDs for {k}')
    return saved['values'], meta


@torch.inference_mode()
def prepare(inputs, root, kind, device, batch_size, reference_shortlist=None):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    path = root / f'{kind}.pt'
    if path.with_suffix('.json').exists():
        return load_bundle(inputs, root, kind)[1]
    expected = identity(inputs, kind)
    ds, collate = create_indexed_parts(inputs.dm, None)
    if len(ds) != 131413:
        raise ValueError('Expected exact Beauty training split')
    v = inputs.novelty.to(device)
    model = (inputs.teacher if kind == 'sasrec' else inputs.model).to(device).eval()
    trie = SIDTrie(inputs.tokens,device) if kind == 'self' else None
    outputs = {k:torch.empty(len(ds),dtype=torch.float64 if k == 'sasrec_log_z' else torch.long)
               for k in KEYS[kind]}
    start = time.monotonic()
    for rows in torch.arange(len(ds)).split(batch_size):
        batch = _move(collate(rows.tolist()), device)
        if not torch.equal(batch['example_indices'].cpu(), rows):
            raise ValueError('Shortlist row order differs')
        history = unique_history(batch)
        if kind == 'sasrec':
            scores = teacher_scores(model, batch)
            top, joint = dense_anchors(scores, v[1:], history)
            allowed = eligible_mask(history, len(inputs.tokens))
            z = scores.double().masked_fill(~allowed, -torch.inf).logsumexp(1)
            values = top, joint, z
        else:
            batch = {key:batch[key] for key in HISTORY_KEYS}
            ids, scores = decode(model, batch, trie, decoder='beam', k=100,
                                 temperature=1., normalized=True)
            rank = (scores.double()+8*v[ids].double().clamp_min(.05).log()).argmax(1)
            values = ids[:,0], ids.gather(1,rank[:,None]).squeeze(1)
            if (torch.stack(values,dim=1)[:,:,None] == history[:,None,:]).any():
                raise ValueError('Ineligible frozen Beam-100 anchor')
        for k,x in zip(KEYS[kind], values):
            outputs[k][rows] = x.cpu()
    if reference_shortlist:
        top, joint, _ = load_rt21_shortlist(inputs, reference_shortlist)
        if not torch.equal(top,outputs['teacher_top']) or not torch.equal(joint,outputs['joint_top']):
            raise ValueError('Recomputed SASRec anchors differ from authenticated Pilot 2.1')
    tmp = path.with_suffix('.tmp')
    torch.save(dict(identity=expected,values=outputs),tmp)
    tmp.replace(path)
    _write(path.with_suffix('.json'), dict(**expected, sha256=sha256_file(path), batch_size=batch_size,
                                         device=str(device), seconds=time.monotonic()-start))
    return load_bundle(inputs,root,kind)[1]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--kind',choices=KEYS,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--reference-shortlist',type=Path)
    a = p.parse_args()
    cfg=read_json(a.config)
    inputs=(load_inputs if a.kind=='sasrec' else load_teacher_free_inputs)(cfg)
    print(prepare(inputs,a.output,a.kind,a.device,a.batch_size,a.reference_shortlist),flush=True)
