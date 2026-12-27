"""Exact teacher transitions in a tree of unique semantic IDs."""
import torch
from torch import nn

from flowrec.evaluation.sid_decoding import SIDTrie
from flowrec.models.sid_beam import eligible_log_probs


class EligibleTrie(SIDTrie):
    """Reuse the decoder topology but look up eligibility only below visited nodes."""
    def __init__(self, tokens, device):
        super().__init__(tokens, device)
        self.edges = list(zip(self.edge_tokens, self.children, self.sizes))
        self.tokens = nn.functional.pad(tokens, (0, 0, 1, 0)).to(device)
        self.n = tokens.size(0)

    def branches(self, depth, parents, history):
        edge, child_table, _ = self.edges[depth]
        child = child_table[parents]
        tokens = edge[parents]
        valid = self.eligible(depth, child, history)
        return tokens.clamp_min(0), child.clamp_min(0), valid

    def transitions(self, logits, items, history, q=None, *, strict=True):
        if not strict and q is not None:
            raise ValueError("Non-strict mode is for scoring, not training")
        outside = (items < 1) | (items > self.n)
        if strict and outside.any():
            row, col = outside.nonzero()[0].tolist()
            raise ValueError(f"Candidate outside the SID catalog row={row} item={items[row,col].item()} depth=0")
        if ((history < 0) | (history > self.n)).any():
            raise ValueError("History outside the SID catalog")
        items = items.clamp(1, self.n)
        inaccessible = outside
        if q is not None:
            q = q.detach()
        parents = torch.zeros_like(items)
        selected, targets, cross_entropies = [], [], []
        for d in range(len(self.edges)):
            tokens, child, valid = self.branches(d, parents, history)
            log_p = eligible_log_probs(logits[:, :, d].gather(-1, tokens).masked_fill(~valid, -torch.inf))
            truth = self.tokens[items, d, None]
            match = tokens.eq(truth) & valid
            missing = inaccessible | ~match.any(-1)
            inaccessible = missing
            if strict and missing.any():
                row, col = missing.nonzero()[0].tolist()
                raise ValueError(f"Forbidden SID row={row} item={items[row,col].item()} depth={d}")
            chosen = match.long().argmax(-1, keepdim=True)
            selected.append(log_p.gather(-1, chosen).squeeze(-1).masked_fill(missing, -torch.inf))
            if q is not None:
                if d + 1 == len(self.edges):
                    # A unique SID ends at one item. No batch x catalog buffer at the leaf.
                    index = self.leaf_items[child] - 1
                    branch = q.gather(1, index.flatten(1)).reshape_as(child)
                else:
                    masses = q.new_zeros((q.size(0), self.edges[d][2].numel()))
                    masses.scatter_add_(1, self.paths[d][1:].expand_as(q), q)
                    branch = masses.gather(1, child.flatten(1)).reshape_as(child)
                branch = branch.masked_fill(~valid, 0)
                mass = branch.sum(-1, keepdim=True)
                if not (mass > 0).all():
                    raise ValueError("Zero target mass at sampled SID prefix")
                branch = branch / mass
                targets.append(branch.gather(-1, chosen).squeeze(-1).log())
                cross_entropies.append(-(branch * log_p.masked_fill(~valid, 0)).sum(-1))
            parents = child.gather(-1, chosen).squeeze(-1)
        path = torch.stack(selected, -1)
        if not strict:
            path = path.masked_fill(inaccessible.unsqueeze(-1), -torch.inf)
        return path, torch.stack(targets, -1) if targets else None, torch.stack(cross_entropies, -1) if cross_entropies else None

    @torch.no_grad()
    def policy_sample(self, base, encoded, hist, m):
        if (hist.ne(0).sum(1) >= self.n).any():
            raise ValueError("No eligible items")
        b = hist.size(0)
        parents = hist.new_zeros((b, m))
        paths = hist.new_zeros((b, m, len(self.edges)))
        for d in range(len(self.edges)):
            logits = base.candidate_token_logits(encoded, candidate_token_ids=paths[:, :, :d + 1])[:, :, -1]
            tokens, child, valid = self.branches(d, parents, hist)
            p = logits.gather(-1, tokens).masked_fill(~valid, -torch.inf).softmax(-1)
            a = torch.multinomial(p.flatten(0, 1), 1).reshape(b, m, 1)
            parents = child.gather(-1, a).squeeze(-1)
            paths[:, :, d] = tokens.gather(-1, a).squeeze(-1)
        return self.leaf_items[parents]

    def uniform_sample(self, history, m):
        """Uniform with replacement using rank selection among gaps in the observed IDs."""
        n = self.n - history.ne(0).sum(1)
        items = (torch.rand((len(n), m), device=n.device, dtype=torch.float64) * n[:, None]).long() + 1
        for seen in history.sort(1).values.unbind(1):
            items += (seen[:, None] > 0) & (items >= seen[:, None])
        return items
