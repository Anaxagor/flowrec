"""Offline distribution diagnostics for selected checkpoints of an existing Pareto pilot."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.pareto_cache import ranker, targets
from scripts.beauty_conditional.train import (
    ConditionalTiger, EligibleTrie, _move, _write, eligible_mask, log_components,
    teacher_scores, unique_history,
)
from scripts.mor_amazon.inputs import load_inputs


def all_leaves(model, trie, batch):
    """Eligible transition law used by the loss. Beam scores are a separate quantity."""
    encoded = model.encoded_batch(batch)
    history = unique_history(batch)
    allowed = eligible_mask(history, trie.n)
    fallback = allowed.long().argmax(1, keepdim=True)
    ids = torch.arange(trie.n, device=history.device).expand_as(allowed)
    ids = torch.where(allowed, ids, fallback) + 1
    chunks = []
    for items in ids.split(512, dim=1):
        logits = model.base.candidate_token_logits(encoded, candidate_token_ids=trie.tokens[items])
        lp, _, _ = trie.transitions(logits, items, history)
        chunks.append(lp.double().sum(-1).exp())
    p = torch.cat(chunks, 1).masked_fill(~allowed, 0)
    torch.testing.assert_close(p.sum(1), torch.ones_like(p[:, 0]), atol=2e-5, rtol=0)
    return p / p.sum(1, keepdim=True)


def comparable_pairs(s, v, ok, rng):
    # Rejection sampling for a uniform sample of ordered, strictly dominating pairs.
    a, b = rng.choice(np.flatnonzero(ok), size=(2, 65536), replace=True)
    keep = (s[a] >= s[b]) & (v[a] >= v[b]) & ((s[a] > s[b]) | (v[a] > v[b]))
    if keep.sum() < 4096:
        raise ValueError("Too few dominating pairs")
    return a[keep][:4096], b[keep][:4096]


@torch.no_grad()
def run(args):
    inputs = load_inputs("beauty", "tiger", args.root)
    cfg = json.loads((args.pilot / "config.json").read_text())
    summary = json.loads((args.pilot / "summary.json").read_text())
    if cfg["cache"]["identity"]["bundle"] != inputs.manifest_sha256 or len(summary["runs"]) != 5:
        raise ValueError("Incomplete pilot or wrong input bundle")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    raw = inputs.dm.val_dataloader()
    rng = np.random.default_rng(42)
    idx = rng.choice(cfg["size"], 4 if cfg["smoke"] else 64, replace=False)
    cpu = list(DataLoader(raw.dataset, sampler=idx.tolist(), collate_fn=raw.collate_fn,
                          batch_size=4, num_workers=0))
    batches = [_move(b, args.device) for b in cpu]
    trie = EligibleTrie(inputs.tokens, args.device)
    teacher = inputs.teacher.to(args.device).eval()
    novelty = inputs.novelty[1:].to(args.device)
    scores, nov = log_components(torch.cat([teacher_scores(teacher, b) for b in batches]), novelty)
    s, v = scores.cpu().numpy(), nov.cpu().numpy()
    ok = torch.cat([eligible_mask(unique_history(b), trie.n) for b in batches]).cpu().numpy()
    sweep = ranker(out, v)
    ranks = np.stack([sweep(a, mask) for a, mask in zip(s, ok)])
    survival, depth = [targets(ranks[:, i], "cpu").numpy() for i in range(2)]
    front = ranks[:, 0] == 1
    pairs = [comparable_pairs(a, v, mask, rng) for a, mask in zip(s, ok)]
    np.savez(out / "reference.npz", indices=idx, scores=s, novelty=v, ranks=ranks)
    rows = {}
    net = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False).to(args.device).eval()
    for entry in [None, *summary["runs"]]:
        name, step = "initial", 0
        if entry:
            name, step = entry["name"], entry["best"]["step"]
            path = args.pilot / name / f"step-{step}.pt"
            if sha256_file(path) != entry["best"]["checkpoint"]:
                raise RuntimeError("Checkpoint does not match validation")
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        p = torch.cat([all_leaves(net, trie, b).cpu() for b in batches]).numpy()
        metrics = dict(tv_survival=np.abs(p - survival).sum(1) / 2, tv_depth=np.abs(p - depth).sum(1) / 2,
                       front_mass=(p * front).sum(1), order_error=np.array([
                           (row[a] <= row[b]).mean() for row, (a, b) in zip(p, pairs)]))
        np.savez(out / f"{name}.npz", probabilities=p, **metrics)
        rows[name] = dict(step=step, **{k: float(m.mean()) for k, m in metrics.items()})
        print(name, rows[name], flush=True)
    _write(out / "diagnostics.json", dict(seed=42, histories=len(idx), pairs_per_history=4096,
           split="validation", policy="eligible_children", selection="best", rows=rows,
           survival_front_mass=float((survival * front).sum(1).mean()),
           depth_front_mass=float((depth * front).sum(1).mean())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
