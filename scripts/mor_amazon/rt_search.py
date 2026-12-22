"""Validation-only RT diagnostic. Save log p0 in catalog order for later objectives."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.beauty_conditional.evaluate import OMEGAS, _point_metrics
from scripts.beauty_conditional.train import EligibleTrie, _move
from .controls import exhaustive, tilted_top
from .inputs import load_inputs, sha256_file
from .models import decode


def exact_beam(log_weights, trie, k=10):
    """Prune by unconditional subtree mass. Break prefix ties by SID and leaf ties by item ID."""
    q = log_weights.double().softmax(1)
    if not ((q > 0).sum(1) >= k).all():
        raise ValueError("Insufficient supported items")
    top = log_weights.argsort(dim=1, descending=True, stable=True)[:, :k]
    live = torch.ones_like(q, dtype=torch.bool)
    kept = []
    for path, sizes in zip(trie.paths[:-1], trie.sizes[:-1]):
        nodes = path[1:].expand_as(q)
        mass = q.new_zeros(len(q), len(sizes)).scatter_add_(1, nodes, q * live)
        chosen = mass.argsort(dim=1, descending=True, stable=True)[:, :k]
        mask = torch.zeros_like(mass, dtype=torch.bool).scatter_(1, chosen, True)
        live &= mask.gather(1, nodes) & (q > 0)
        kept.append(live.gather(1, top).double().mean(1))
    beam = log_weights.masked_fill(~live, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :k]
    if not live.gather(1, beam).all():
        raise ValueError("Beam lost support")
    kept.append((beam[:, :, None] == top[:, None]).any(1).double().mean(1))
    return top + 1, beam + 1, kept, q.gather(1, top).sum(1)


@torch.inference_mode()
def run(a):
    inputs = load_inputs(a.dataset, 'tiger', root=a.root)
    loader = inputs.dm.val_dataloader()
    n = len(loader.dataset)
    if not 0 <= a.users <= n or min(a.batch, a.chunk) < 1:
        raise ValueError("Invalid sample size or batch")
    indices = np.random.default_rng(a.seed).permutation(n)[:a.users or n]
    batches = torch.utils.data.DataLoader(loader.dataset, sampler=indices.tolist(),
                                          collate_fn=loader.collate_fn, batch_size=a.batch)
    model = inputs.model.to(a.device).eval()
    trie = EligibleTrie(inputs.tokens, a.device)
    cpu = EligibleTrie(inputs.tokens, 'cpu')
    v = inputs.novelty.double()
    vectors = torch.nn.functional.normalize(inputs.vectors.float(), dim=1)
    pop = pd.read_parquet(a.root/'inputs'/a.dataset/'item_features.parquet')['pop_train'].to_numpy()
    folder = a.output/a.dataset
    folder.mkdir(parents=True, exist_ok=False)
    cache = np.lib.format.open_memmap(folder/'logp.npy', mode='w+', dtype='float64',
                                      shape=(len(indices), trie.n))
    offset, frames, mapping = 0, [], []
    for step, raw in enumerate(batches):
        batch = _move(raw, a.device)
        lp = exhaustive(model, batch, trie, a.chunk).cpu()
        pool, scores = decode(model, batch, trie, decoder='beam', k=100, normalized=True)
        pool, scores = pool.cpu(), scores.cpu()
        torch.testing.assert_close(lp.gather(1, pool-1), scores.double(), atol=2e-4, rtol=1e-5)
        cache[offset:offset+len(lp)] = lp.numpy()
        users = raw['user_ids'].reshape(-1).tolist()
        mapping.extend(users)
        offset += len(lp)
        for w in OMEGAS:
            logw = lp + 8*(1-w)*v[1:].clamp_min(.05).log()
            exact, beam, kept, mass = exact_beam(logw, cpu)
            check = tilted_top(torch.arange(1, trie.n+1).expand_as(lp), lp, v, w, 'v005')
            if not torch.equal(check, exact):
                raise ValueError("B0_exact mismatch")
            rerank = tilted_top(pool, scores, v, w, 'v005')
            for name, items in [('exact', exact), ('beam', beam), ('B0b', rerank)]:
                m = _point_metrics(items, raw, v, inputs.tail, vectors)
                m.pop('rank_novelty')
                frame = pd.DataFrame(m).assign(user_id=users, method=name, omega=w,
                    hr=items.eq(raw['target_item_ids'].reshape(-1,1)).any(1).numpy(),
                    arp=pop[items.numpy()-1].mean(1), items=items.tolist(), mass10=mass.numpy())
                if name == 'beam':
                    for depth, part in enumerate(kept, 1):
                        frame[f'retain_{depth}'] = part.numpy()
                frames.append(frame)
        if step % 25 == 0:
            cache.flush()
            print(a.dataset, offset, '/', len(indices), flush=True)
    cache.flush()
    if len(set(mapping)) != len(indices):
        raise ValueError("Validation identities mismatch")
    np.save(folder/'user_ids.npy', mapping)
    rows = pd.concat(frames, ignore_index=True)
    rows.to_parquet(folder/'validation.parquet', index=False)
    summary = []
    for (w, name), group in rows.groupby(['omega','method']):
        metrics = group.select_dtypes(include=['number','bool']).drop(
            columns=['user_id','target_item_id','omega','tail']).mean().to_dict()
        summary.append(dict(omega=w, method=name, **metrics,
            tail_ndcg=group.loc[group['tail'],'ndcg'].mean(),
            coverage=np.unique(group['items'].tolist()).size/trie.n))
    pd.DataFrame(summary).to_csv(folder/'summary.csv',index=False)
    receipt = dict(dataset=a.dataset, backbone='tiger', split='validation', users=offset,
                   seed=a.seed, omegas=OMEGAS, input_sha256=inputs.manifest_sha256,
                   code_sha256=sha256_file(Path(__file__)), logp_columns='item_id minus one',
                   files={p.name:sha256_file(p) for p in folder.iterdir() if p.is_file()})
    (folder/'complete.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=['beauty','instruments'], required=True)
    p.add_argument('--users', type=int, default=1024, help='0 for full validation')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--chunk', type=int, default=32)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    run(p.parse_args())
