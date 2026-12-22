"""Batched Integrated slate teacher, full-prefix TIGER and its rank-only control."""
import math

import torch
from torch.nn import functional as F

from scripts.beauty_conditional.pareto_slate import mass
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.sequential_front import K
from scripts.beauty_conditional.train import unique_history, weighted_sft


def intervals(s, v):
    """Current winning intervals on build_band rows. Removed/padded V is zero."""
    prev = F.pad(v.cummax(-1).values[..., :-1], (1, 0))
    record = v > prev
    left = (torch.atan2(prev, s) * (2 / math.pi)).masked_fill(~record, 1.)
    # For each record, its right boundary is the next record's left boundary.
    following = left.flip(-1).cummin(-1).values.flip(-1)
    right = F.pad(following[..., 1:], (0, 1), value=1.)
    return left, right


@torch.no_grad()
def draw_slate(ids, s, v, omega, uniforms, check=False):
    """Sequential posterior draws with one latent direction per list."""
    w = omega.double()[:, None]
    lo, hi = torch.zeros_like(w), torch.ones_like(w)
    choices, targets = [], []
    for u in uniforms.unbind(1):
        a, b = intervals(s, v)
        a = torch.maximum(a, lo)
        b = torch.minimum(b, hi)
        q = mass(a, b, w).masked_fill(b <= a, 0.)
        q = q / q.sum(-1, keepdim=True)
        cdf = q.cumsum(-1)
        j = torch.searchsorted(cdf, u[:, None] * cdf[:, -1:], right=True)
        lo, hi = a.gather(1, j), b.gather(1, j)
        v = v.scatter(1, j, 0.)
        choices.append(j)
        targets.append(q)
    pos, q = torch.cat(choices, 1), torch.stack(targets, 1)
    items = ids.gather(1, pos)
    if check:
        torch.testing.assert_close(q.sum(-1), torch.ones_like(q[:, :, 0]))
        torch.testing.assert_close(q.gather(2, pos[:, :, None]).prod(1), mass(lo, hi, w),
                                   rtol=1e-9, atol=1e-14)
        assert (items > 0).all() and (items.sort(1).values.diff(dim=1) > 0).all()
    return items, q


class SlateTiger(RTConditionalTiger):
    """Both variants get a zero-initialized rank offset at each new item after #1."""

    def __init__(self, base, context):
        super().__init__(base, injection="output_concat", encoding="raw")
        if context not in ("conditional", "rank_only"):
            raise ValueError(context)
        self.context = context
        self.rank_offset = torch.nn.Parameter(self.model.shared.weight.new_zeros(K - 1, self.config.d_model))

    def _project(self, states):
        if self.model.config.tie_word_embeddings:
            states = states * self.model.model_dim**-0.5
        return self.model.lm_head(states).float()

    def slate_logits(self, encoded, tokens):
        n, k, width = tokens.shape
        hidden, history_mask = self._history_encoder_outputs(encoded)
        # Shift the entire list for Conditional. For Rank-only start every item
        # at BOS and isolate the causal blocks. A mask alone leaks the last SID token.
        shifted = F.pad(tokens.flatten(1)[:, :-1], (1, 0), value=self.decoder_start_token_id)
        mask = None
        if self.context == "rank_only":
            shifted[:, ::width] = self.decoder_start_token_id
            pos = torch.arange(k * width, device=tokens.device)
            valid = (pos[:, None] >= pos) & (pos[:, None] // width == pos // width)
            mask = hidden.new_zeros(valid.shape).masked_fill(~valid, -torch.inf)[None, None]
        emb = self.model.decoder.embed_tokens(shifted)
        emb[:, width::width] = emb[:, width::width] + self.rank_offset[:k-1]
        with self.decoder_condition(encoded["omega"]):
            states = self.model.decoder(inputs_embeds=emb, attention_mask=mask,
                                        encoder_hidden_states=hidden, encoder_attention_mask=history_mask,
                                        use_cache=False, return_dict=True).last_hidden_state
            return self._project(states).reshape(n, k, width, -1)

    @torch.inference_mode()
    def sample(self, trie, batch, generator, *, first_items=None, trace=False):
        """Ancestral T=1 decoding. No SASRec scores, band, targets or beam."""
        hist = unique_history(batch)
        n = len(hist)
        if (trie.n - hist.ne(0).sum(1) < K).any():
            raise ValueError("Too few eligible items")
        if first_items is not None and (first_items.shape != (n,) or (first_items < 1).any()
                or (first_items > trie.n).any() or (hist == first_items[:, None]).any()):
            raise ValueError("Invalid first items")
        enc, hist_mask = self._history_encoder_outputs(batch)
        items = hist.new_empty(n, K)
        last = hist.new_full((n, 1), self.decoder_start_token_id)
        cache, recorded = None, []
        with self.decoder_condition(batch["omega"]):
            for t in range(K):
                if self.context == "rank_only":
                    cache = None
                    last = hist.new_full((n, 1), self.decoder_start_token_id)
                blocked = torch.cat((hist, items[:, :t]), 1)
                parent = hist.new_zeros(n, 1)
                for d in range(len(trie.edges)):
                    emb = self.model.decoder.embed_tokens(last)
                    if t and d == 0:
                        emb = emb + self.rank_offset[t-1]
                    out = self.model.decoder(inputs_embeds=emb, encoder_hidden_states=enc,
                                             encoder_attention_mask=hist_mask, use_cache=True,
                                             past_key_values=cache, return_dict=True)
                    cache = out.past_key_values
                    logits = self._project(out.last_hidden_state)
                    if trace:
                        recorded.append(logits)
                    labels, children, legal = trie.branches(d, parent, blocked)
                    scores = logits.gather(-1, labels).masked_fill(~legal, -torch.inf)
                    # Keep later random draws aligned across free and forced-start probes.
                    take = torch.multinomial(scores[:, 0].softmax(-1), 1, generator=generator)
                    if first_items is not None and t == 0:
                        take = (labels.eq(trie.tokens[first_items, d, None, None]) & legal).long().argmax(-1)
                    last = labels[:, 0].gather(1, take)
                    parent = children[:, 0].gather(1, take)
                items[:, t] = trie.leaf_items[parent[:, 0]]
        if trace:
            return items, torch.cat(recorded, 1)
        return items


def losses(model, trie, batch, band_rows, uniforms, check=False):
    ids, s, v = band_rows
    items, q = draw_slate(ids, s, v, batch["omega"], uniforms, check)
    hist = unique_history(batch)
    encoded = model.encoded_batch(batch)
    gold = batch["target_token_ids"]
    scores = model.candidate_token_logits(encoded, candidate_token_ids=gold[:, None])[:, 0]
    sft = weighted_sft(scores, gold, batch["target_token_mask"], scores.new_ones(len(items)))
    logits = model.slate_logits(encoded, trie.tokens[items])
    terms = []
    for t in range(K):
        target = q.new_zeros(len(ids), trie.n + 1).scatter_add_(1, ids, q[:, t])[:, 1:]
        excluded = torch.cat((hist, items[:, :t]), 1)
        _, truth, ce = trie.transitions(logits[:, t:t+1], items[:, t:t+1], excluded, target)
        if check:
            assert not (items[:, t:t+1] == excluded).any()
            torch.testing.assert_close(truth.sum(-1).exp(), target.gather(1, items[:, t:t+1]-1),
                                       rtol=1e-9, atol=1e-14)
        terms.append(ce.mean())
    return sft, torch.stack(terms).mean()
