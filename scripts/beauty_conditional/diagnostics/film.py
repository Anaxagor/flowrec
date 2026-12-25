"""Score FiLM policies before any beam pruning. Use small batches on large catalogs."""

import math
import torch

from scripts.beauty_conditional import classic_full as c


class Tree:
    # Each row of the packed decoder is one distinct prefix incl BOS.
    def __init__(self, tokens, bos, device=None):
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Expected a nonempty item by SID token matrix")
        self.device = torch.device(device or tokens.device)
        self.length = tokens.size(1)

        def g(x):
            return torch.as_tensor(x, device=self.device, dtype=torch.long)

        tokens = tokens.cpu().numpy()
        levels = [{} for _ in range(self.length + 1)]
        allpref = []
        for d in range(self.length + 1):
            for code in sorted(set(map(tuple, tokens[:, :d]))):
                levels[d][code] = len(allpref)
                allpref.append(code)
        self.n = len(allpref) - len(tokens)
        if len(levels[-1]) != len(tokens):
            raise ValueError("Semantic IDs must be unique")
        self.ids = g([x[-1] if x else bos for x in allpref[: self.n]])
        self.depth = g([len(x) for x in allpref[: self.n]])
        self.anc = g(
            [
                [levels[d][x[:d]] if d <= len(x) else 0 for d in range(self.length)]
                for x in allpref[: self.n]
            ]
        )
        self.parents = g([levels[len(x) - 1][x[:-1]] for x in allpref[1:]])
        self.action = g([x[-1] for x in allpref[1:]])
        self.paths = g([[levels[d][tuple(x[:d])] - 1 for d in range(1, self.length + 1)] for x in tokens])
        self.count = torch.bincount(self.paths.flatten(), minlength=len(self.parents))
        self.rows = self.parents[self.paths]

    def support(self, h):
        blocked = self.paths[h - 1].masked_fill((h == 0).unsqueeze(-1), 0)
        left = self.count.expand(len(h), -1).clone()
        left.scatter_add_(
            1, blocked.flatten(1), -(h != 0).long().unsqueeze(-1).expand_as(blocked).flatten(1)
        )
        return left > 0

    def setup(self, m):
        if m.training or m.injection not in {"decoder_film", "output_film"}:
            raise ValueError("Use a FiLM TIGER model in eval mode")
        self.m = m
        self.dec = m.injection == "decoder_film"
        self.layers = [l.block if self.dec else l for l in m.model.decoder.block]
        a = self.layers[0].layer[0].SelfAttention
        bias = a.compute_bias(self.length, self.length, device=self.depth.device)[0].transpose(0, 1)
        self.bias = bias[self.depth].masked_fill(
            (torch.arange(self.length, device=self.device) > self.depth[:, None])[:, None, :], -torch.inf
        )

    def hidden(self, enc, mask):
        m = self.m
        x = m.model.decoder.embed_tokens(self.ids)[None]
        # Self-attention is causal: each node needs only its ancestors plus itself.
        for k, block in enumerate(self.layers):
            if self.dec:
                from scripts.beauty_conditional.rt_model import _condition_rows

                scale, shift = _condition_rows(m._owner, len(x), k).chunk(2, -1)
                x = x * (1 + scale[:, None]) + shift[:, None]
            att, cross, ff = block.layer
            z = att.layer_norm(x)
            a = att.SelfAttention
            n, p, _ = z.shape
            H, D = a.n_heads, a.key_value_proj_dim
            q = a.q(z).view(n, p, H, D)
            key = a.k(z).view(n, p, H, D)
            val = a.v(z).view(n, p, H, D)
            scores = torch.stack([(q * key.index_select(1, col)).sum(-1) for col in self.anc.unbind(1)], -1)
            probs = (scores + self.bias).softmax(-1)
            y = sum(
                val.index_select(1, col) * probs[..., d, None] for d, col in enumerate(self.anc.unbind(1))
            )
            x = x + a.o(y.flatten(2))
            if k == 0:
                x = x.expand(len(enc), -1, -1)
            x = cross(x, key_value_states=enc, attention_mask=mask)[0]
            x = ff(x)
        return m.model.decoder.final_layer_norm(x)

    def norm(self, edge, active):
        # Normalize separately over the valid children of every prefix.
        par = self.parents.expand(len(edge), -1)
        z = edge.masked_fill(~active, -torch.inf)
        largest = edge.new_full((len(edge), self.n), -torch.inf)
        largest.scatter_reduce_(1, par, z, "amax")
        centered = z - largest.clamp_min(torch.finfo(z.dtype).min).gather(1, par)
        den = torch.zeros_like(largest).scatter_add_(1, par, centered.exp())
        lp = centered - den.clamp_min(torch.finfo(z.dtype).tiny).log().gather(1, par)
        return lp[:, self.paths].sum(-1)

    def policies(self, hidden, active, check=None):
        logits = self.m.model.lm_head(hidden)
        if check is not None:
            b, trie, ids = check
            native = self.m.candidate_token_logits(b, candidate_token_ids=trie.tokens[ids])
            ref = logits[:, self.rows[ids[0] - 1]]
            torch.testing.assert_close(native, ref, rtol=3e-5, atol=6e-5)
        edge = logits.flatten(1).index_select(1, self.parents * logits.size(2) + self.action)
        # Exact sequence score under historical beam search, with no pruning.
        raw = logits.log_softmax(-1).flatten(1).index_select(1, self.parents * logits.size(2) + self.action)
        raw = raw[:, self.paths].sum(-1)
        train = self.norm(edge, active)
        valid = self.norm(edge, torch.ones_like(active))
        if check is not None:
            hist = c.unique_history(b)
            lp = trie.transitions(native, ids, hist, strict=False)[0].sum(-1)
            allowed = ~(ids[:, :, None] == hist[:, None, :]).any(-1)
            torch.testing.assert_close(
                train.gather(1, ids - 1)[allowed], lp[allowed].to(train.dtype), rtol=3e-5, atol=8e-5
            )
            nr = native.log_softmax(-1).gather(-1, trie.tokens[ids].unsqueeze(-1)).squeeze(-1).sum(-1)
            torch.testing.assert_close(raw.gather(1, ids - 1), nr, rtol=3e-5, atol=8e-5)
            for x in [train, valid]:
                torch.testing.assert_close(
                    x.exp().sum(1), torch.ones(len(b["user_ids"]), device=self.device), rtol=0, atol=3e-5
                )
        return train, valid, raw


@torch.inference_mode()
def prebeam(model, tokens, batch, weights=(0.0, 0.25, 0.5, 0.75, 1.0), *, check=False):
    """Yield omega, log p(unseen), log p(trie), historical unpruned log score.

    Catalog column j corresponds to one-based item ID j+1. The last score includes
    invalid-token mass in its normalizer, matching the historical decoder.
    """
    hist = c.unique_history(batch)
    dev = hist.device
    tree = Tree(tokens, model.decoder_start_token_id, dev)
    tree.setup(model)
    active = tree.support(hist)
    enc, mask = model._history_encoder_outputs(batch)
    mask = (1.0 - mask[:, None, None].to(enc.dtype)) * torch.finfo(enc.dtype).min
    hidden = None
    if check:
        trie = c.EligibleTrie(tokens, dev)
        ids = (
            torch.linspace(1, len(tokens), min(len(tokens), 48), device=dev)
            .long()[None]
            .expand(len(hist), -1)
        )
    for w in weights:
        with model.decoder_condition(w):
            if tree.dec or hidden is None:
                hidden = tree.hidden(enc, mask)
            reference = (dict(batch, omega=w), trie, ids) if check else None
            scores = tree.policies(hidden, active, reference)
        yield w, *scores


def sample_without_replacement(log_scores, temperature, k=10, *, generator=None, noise=None):
    """Gumbel top-k. Reuse a noise matrix for paired comparisons across weights."""
    if not math.isfinite(temperature) or temperature <= 0 or k < 1 or log_scores.ndim != 2:
        raise ValueError("Expected positive temperature and k and a row of scores per user")
    if (torch.isfinite(log_scores).sum(-1) < k).any() or not torch.isfinite(
        log_scores.max(-1).values
    ).all():
        raise ValueError("Need at least k eligible items per row and no NaN or +inf")
    if noise is None:
        noise = -torch.empty_like(log_scores).exponential_(generator=generator).log()
    elif noise.shape != log_scores.shape or not torch.isfinite(noise).all():
        raise ValueError("Supply a finite Gumbel draw for each score")
    return (log_scores + temperature * noise).topk(k, dim=-1).indices + 1
