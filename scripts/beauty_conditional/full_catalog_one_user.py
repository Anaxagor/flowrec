"""One fixed Beauty/Instruments LOO history, one exact catalog gradient per update."""
import argparse
import json
import time
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from scripts.mor_amazon.inputs import load_inputs
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.train import (EligibleTrie, _move, eligible_mask, log_components,
                                             log_utility, teacher_scores, unique_history)

METHODS = ("tb", "db", "subtb", "q_mse", "item_ce", "prefix_ce")


class Catalog:
    def __init__(self, trie, reward):
        self.trie = trie
        self.ids = (reward > 0).nonzero().flatten() + 1
        self.q = reward / reward.sum()
        self.levels = []
        flows = [reward.sum().expand_as(reward)]
        parents = torch.zeros_like(trie.paths[0][1:])
        for depth, (edge, children, sizes) in enumerate(trie.edges):
            path = trie.paths[depth][1:]
            mass = reward.new_zeros(sizes.numel()).scatter_add_(0, path, reward)
            flows.append(mass[path])
            branch = mass[children.clamp_min(0)].masked_fill(children < 0, 0)
            valid = branch > 0
            branch = branch / branch.sum(-1, keepdim=True).clamp_min(torch.finfo(reward.dtype).tiny)
            # Locate each item's action in its parent's compact outgoing edge table.
            chosen = (children[parents] == path[:, None]).long().argmax(-1)
            assert torch.equal(edge[parents, chosen], trie.tokens[1:, depth])
            self.levels.append((parents, edge.clamp_min(0), chosen, valid, branch))
            parents = path
        torch.testing.assert_close(flows[-1], reward)
        self.logflows = torch.stack(flows, dim=1).log()

    def transitions(self, logits, rows, prefix_ce=False):
        selected, ce = [], []
        for depth, (parents, edge, chosen, valid, target) in enumerate(self.levels):
            nodes = parents[rows]
            logp = logits[:, depth].gather(-1, edge[nodes]).masked_fill(~valid[nodes], -torch.inf).log_softmax(-1)
            selected.append(logp.gather(-1, chosen[rows,None]).flatten())
            if prefix_ce:
                ce.append(-(target[nodes] * logp.masked_fill(~valid[nodes], 0)).sum(-1))
        return torch.stack(selected, dim=1), ce

    def contribution(self, method, logits, ids):
        rows = ids - 1
        flows = self.logflows[rows]
        if method == "q_mse":
            raw = logits.gather(-1, self.trie.tokens[ids,:,None]).squeeze(-1)
            per_item = (raw - flows[:, 1:]).square().mean(-1)
        else:
            lp, ce = self.transitions(logits, rows, method == "prefix_ce")
            if method == "item_ce":
                return -(self.q[rows] * lp.sum(-1)).sum()
            if method == "prefix_ce":
                per_item = torch.stack(ce, dim=1).mean(-1)
            else:
                residual = lp - flows.diff(dim=1)
                if method == "db":
                    per_item = residual.square().mean(-1)
                elif method == "tb":
                    per_item = residual.sum(-1).square()
                else:
                    assert method == "subtb"
                    sums = torch.nn.functional.pad(residual.cumsum(-1), (1, 0))
                    segments = [sums[:, n:] - sums[:, :-n] for n in range(1, sums.size(1))]
                    per_item = torch.cat(segments, dim=1).square().mean(-1)
        return per_item.sum() / self.ids.numel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["beauty", "instruments"])
    parser.add_argument("--task", required=True, type=int, choices=range(30))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full-batch", action="store_true",
                        help="Score all eligible items together in one differentiable TIGER pass.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    method, w = METHODS[args.task // 5], args.task % 5 / 4
    inputs = load_inputs(args.dataset, "tiger", Path.cwd())
    _, collate = create_indexed_parts(inputs.dm, None)
    batch = _move(collate([4]), args.device)
    model = RTConditionalTiger(inputs.model).to(args.device).eval()
    omega = torch.tensor([w], device=args.device)
    trie = EligibleTrie(inputs.tokens, args.device)
    with torch.no_grad():
        scores = teacher_scores(inputs.teacher.to(args.device), batch)
        rel, nov = log_components(scores, inputs.novelty[1:].to(args.device)[None])
        allowed = eligible_mask(unique_history(batch), trie.n)
        reward = log_utility(rel, nov, omega, "F1").exp().masked_fill(~allowed, 0)
        catalog = Catalog(trie, reward.flatten())
    chunk_size = catalog.ids.numel() if args.full_batch else 256
    chunks = catalog.ids.split(chunk_size)
    nsteps = 2 if args.smoke else 10000
    config = dict(dataset=args.dataset, method=method, omega=w, steps=nsteps, smoke=args.smoke,
                  example_index=4, user=int(batch["user_ids"].item()), target=int(batch["target_item_ids"].item()),
                  input_manifest=inputs.manifest_sha256, eligible_items=catalog.ids.numel(), sft_weight=0,
                  aux_weight=1, seed=42, tau=8, lr=1e-5, chunk_size=chunk_size, subtb_lambda=1,
                  sampling="exhaustive", dropout=False)
    (args.out/"config.json").write_text(json.dumps(config))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0)
    start = time.monotonic()

    @torch.no_grad()
    def measure(step):
        with model.decoder_condition(omega):
            encoded = model.base.cache_history_encoding(batch)
            pieces = []
            for ids in chunks:
                logits = model.base.candidate_token_logits(encoded, candidate_token_ids=trie.tokens[ids][None])[0]
                lp, _ = catalog.transitions(logits, ids-1)
                pieces.append(lp.double().sum(-1))
        lp = torch.cat(pieces)
        q = catalog.q[catalog.ids-1]
        assert abs(lp.exp().sum().item()-1) < 1e-4
        row = dict(step=step, kl=(q*(q.log()-lp)).sum().item(), tv=(q-lp.exp()).abs().sum().item()/2,
                   seconds=time.monotonic()-start)
        with (args.out/"trace.jsonl").open("a") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        print(row, flush=True)
        return lp

    measure(0)
    for step in range(1, nsteps+1):
        optimizer.zero_grad(set_to_none=True)
        for ids in chunks:
            with model.decoder_condition(omega):
                logits = model.base.candidate_token_logits(batch, candidate_token_ids=trie.tokens[ids][None])[0]
                catalog.contribution(method, logits, ids).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 200 == 0 or step == nsteps:
            lp = measure(step)
    torch.save(dict(item_ids=catalog.ids.cpu(), target=catalog.q[catalog.ids-1].cpu(),
                    log_p=lp.cpu()), args.out/"distribution.pt")
    torch.save(model.state_dict(), args.out/"final.pt")
    (args.out/"summary.json").write_text(json.dumps(dict(config, completed_steps=nsteps, seconds=time.monotonic()-start)))


if __name__ == "__main__":
    main()
