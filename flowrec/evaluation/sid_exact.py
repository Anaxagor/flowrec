"""Reference traversal of the SID trie, shared with the archived Beauty validation study."""
import torch

from flowrec.models.sid_beam import eligible_log_probs
from .sid_decoding import _logits, unique_history


class Exhaustive:
    """Visit all branching SID prefixes. Forced edges cost exactly zero log probability."""
    def __init__(self, trie, tokens, bos):
        self.trie = trie
        self.levels = []
        device = tokens.device
        for d, (children, labels) in enumerate(zip(trie.children, trie.edge_tokens)):
            ids = (children.ge(0).sum(1) > 1).nonzero().flatten()
            if d:
                representatives = torch.zeros(len(children), dtype=torch.long, device=device)
                representatives.scatter_(0, trie.paths[d-1][1:], torch.arange(len(tokens), device=device))
                prefixes = tokens[representatives[ids], :d]
            else:
                prefixes = tokens[:len(ids), :0]
            paths = torch.cat((tokens.new_full((len(ids), 1), bos), prefixes), 1)
            child = children[ids]
            valid = child.ge(0)
            self.levels.append((paths, child, labels[ids], valid, child[valid]))

    def __call__(self, model, batch):
        # Catalog column i-1 corresponds to the one-based item i.
        hist = unique_history(batch)
        n = len(hist)
        encoded = model._history_encoder_outputs(batch)
        scores = torch.zeros((n, len(self.trie.leaf_items)+1), device=hist.device)
        for d, (paths, child, labels, valid, edges) in enumerate(self.levels):
            if not len(paths):
                continue
            active = self.trie.eligible(d, child.expand(n, -1, -1), hist)
            allowed = []
            for start in range(0, len(paths), 250):
                prefix = paths[start:start+250]
                # Padding keeps the packed decoder even for the last chunk.
                pad = (-len(prefix)) % 10
                if pad and len(prefix) > 1:
                    prefix = torch.cat([prefix, prefix[:1].expand(pad, -1)])
                z = _logits(model, encoded, prefix.expand(n, -1, -1))
                lab = labels[start:start+250]
                allowed.append(z[:, :len(lab)].gather(-1, lab.expand(n, -1, -1)))
            lp = eligible_log_probs(torch.cat(allowed, 1).masked_fill(~active, -torch.inf))
            table = scores.new_zeros(n, len(self.trie.sizes[d]))
            table[:, edges] = lp[:, valid]
            scores += table[:, self.trie.paths[d]]
        scores.scatter_(1, hist, -torch.inf)
        scores[:, 0] = -torch.inf
        return scores


def batches(dataset, indices, size, device):
    for start in range(0, len(indices), size):
        batch = dataset.collate_fn([dataset.dataset[i] for i in indices[start:start+size]])
        yield {k: v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
