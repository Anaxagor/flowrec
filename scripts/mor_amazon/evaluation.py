"""One inference pass produces both per-user metrics and long recommendation dumps."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch

from flowrec.evaluation.topk_recommendations import TopKRecommendationWriter, sha256_file
from scripts.beauty_conditional.evaluate import OMEGAS, _parquet, _point_metrics, _write_json
from scripts.beauty_conditional.train import EligibleTrie, _move


def point_path(root, run, split, decoder, omega):
    key = decoder if omega is None else f'{decoder}_omega-{omega:g}'
    return Path(root) / run / split / key


def point_identity(inputs, dataset, backbone, run, split, decoder, omega, checkpoint, seed, normalized):
    return dict(schema=1, dataset=dataset, backbone=backbone, run=run, split=split, decoder=decoder,
                omega=omega, checkpoint=checkpoint, seed=seed, normalized=normalized,
                input_manifest_sha256=inputs.manifest_sha256)


def existing(directory, identity):
    path = directory / 'point.json'
    if not path.is_file():
        return None
    row = json.loads(path.read_text())
    if not all(row.get(k) == v for k,v in identity.items()):
        raise ValueError(f'Point provenance differs: {directory}')
    for name in ('users.parquet','recommendations.parquet','recommendations.parquet.manifest.json'):
        if not (directory/name).is_file():
            raise ValueError(f'Missing {name} in {directory}')
    return dict(row, directory=str(directory))


@contextmanager
def record_point(inputs, directory, identity, expected_users):
    directory.mkdir(parents=True, exist_ok=True)
    tokens = inputs.tokens.cpu()
    novelty = inputs.novelty.cpu().double()
    vectors = torch.nn.functional.normalize(inputs.vectors.cpu().float(),dim=1)
    tail = inputs.tail.cpu()
    writer = TopKRecommendationWriter(output_path=directory/'recommendations.parquet',
        dataset=identity['dataset'], model_tag=f"{identity['backbone']}/{identity['run']}/{directory.name}",
        item_semantic_ids=tokens, item_id_by_semantic_row=torch.arange(1,len(tokens)+1),manifest=identity)
    started = time.monotonic()
    covered = set()
    try:
        with _parquet(directory/'users.parquet') as append:
            def observe(batch, items, outside=None):
                items = items.detach().cpu()
                users = batch.get('raw_user_ids')
                if users is None:
                    users = [inputs.dm.id2user[i] for i in batch['user_ids'].tolist()]
                users = list(map(str,users))
                if items.shape != (len(users),10) or (items.sort(1).values.diff(dim=1)==0).any():
                    raise ValueError('Incomplete or duplicate recommendations')
                seen=batch['history_item_ids'].cpu().masked_fill(~batch['history_mask'].bool().cpu(),0)
                if (items[:,:,None]==seen[:,None,:]).any():
                    raise ValueError('Recommended an observed item')
                writer.observe(dict(batch,raw_user_ids=users),tokens[items-1])
                data = _point_metrics(items,batch,novelty,tail,vectors)
                covered.update(items.flatten().tolist())
                if outside is not None:
                    data['outside_beam100_share'] = outside.detach().cpu().double().mean(1).tolist()
                append(dict(user_id=users,item_ids=items.tolist(),**data))
            yield observe
        df = pd.read_parquet(directory/'users.parquet',columns=['user_id','ndcg','novelty','ild','tail'])
        if len(df) != expected_users or df.user_id.duplicated().any():
            raise ValueError('Incomplete LOO split')
        writer.finalize()
    except BaseException:
        writer.abort()
        raise
    seconds = time.monotonic()-started
    row = dict(identity, users=len(df),ndcg=float(df.ndcg.mean()),novelty=float(df.novelty.mean()),
               ild=float(df.ild.mean()),tail_ndcg=float(df.loc[df['tail'],'ndcg'].mean()),
               coverage=len(covered)/len(tokens),seconds=seconds,seconds_per_user=seconds/len(df),
               directory=str(directory))
    _write_json(directory/'point.json',row)


@torch.inference_mode()
def evaluate_grid(inputs, model, loader, *, dataset,backbone,run,split,checkpoint,output_dir,
                  omegas=OMEGAS,decoders=('beam','sample'),seed=42,normalized=True):
    if "beam" in decoders and normalized is not True:
        raise ValueError("Beam requires eligible_children normalization")
    from .models import condition,decode
    device = next(model.parameters()).device
    trie = EligibleTrie(inputs.tokens,device)
    digest = sha256_file(checkpoint) if Path(checkpoint).is_file() else str(checkpoint)
    rows=[]
    for omega in omegas:
        for decoder in decoders:
            directory=point_path(output_dir,run,split,decoder,omega)
            identity=point_identity(inputs,dataset,backbone,run,split,decoder,omega,digest,seed,normalized)
            row=existing(directory,identity)
            if row is None:
                rng=torch.Generator(device=device).manual_seed(seed)
                with record_point(inputs,directory,identity,len(loader.dataset)) as observe:
                    for raw in loader:
                        batch=_move(raw,device)
                        w=torch.full((len(batch['user_ids']),),1.0 if omega is None else omega,device=device)
                        with condition(model,w):
                            items,_=decode(model,batch,trie,decoder=decoder,k=10,temperature=1.,
                                           generator=rng,normalized=normalized)
                        observe(batch,items)
                row=existing(directory,identity)
            rows.append(row)
    return rows
