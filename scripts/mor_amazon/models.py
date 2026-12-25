"""Eligible semantic-ID policies for full-backbone TIGER and GPT-2 training."""
import copy
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from flowrec.models.gpt2 import GPT2RecModel
from flowrec.models.sid_beam import eligible_log_probs
from scripts.beauty_conditional.evaluate import decode as tiger_decode
from scripts.beauty_conditional.rt21_losses import valid_logp as tiger_logp
from scripts.beauty_conditional.rt22_model import RT22ConditionalTiger, _ConditionedLMHead
from scripts.beauty_conditional.rt_model import _ConditionedBlock, _active_condition
from scripts.beauty_conditional.train import unique_history


class _ConditionedGPT2LMHead(_ConditionedLMHead):
    """The GPT-2 transformer applies ln_f before this projection."""


class RT22ConditionalGPT2(nn.Module):
    """Fully trainable GPT-2 with per-block bias and post-ln_f FiLM and residual."""

    def __init__(self, reference):
        super().__init__()
        self.base = copy.deepcopy(reference).requires_grad_(True)
        blocks = self.model.transformer.h
        dim = self.config.n_embd
        self.bias_size = len(blocks) * dim
        self._owner = object()
        for level, block in enumerate(blocks):
            blocks[level] = _ConditionedBlock(block, self._owner, level)
        self.model.lm_head = _ConditionedGPT2LMHead(self.model.lm_head, self._owner)
        self.conditioner = nn.Sequential(
            nn.Linear(2, dim), nn.Tanh(),
            nn.Linear(dim, self.bias_size + 2 * dim + self.model.lm_head.rank),
        ).to(self.model.lm_head.weight)
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    @property
    def model(self):
        return self.base.model

    @property
    def config(self):
        return self.base.config

    def conditioning_parameters(self):
        yield from self.conditioner.parameters()
        yield from self.model.lm_head.down.parameters()
        yield from self.model.lm_head.up.parameters()

    @contextmanager
    def decoder_condition(self, omega):
        w = torch.as_tensor(omega, device=self.conditioner[0].weight.device,
                            dtype=self.conditioner[0].weight.dtype)
        if w.ndim > 1 or not w.numel() or not ((w >= 0) & (w <= 1)).all():
            raise ValueError("omega must be a scalar or nonempty vector in [0,1]")
        w = w.reshape(-1)
        dim = self.config.n_embd
        bias, gamma, beta, raw = self.conditioner(torch.stack((w, 1 - w), -1)).split(
            (self.bias_size, dim, dim, self.model.lm_head.rank), -1)
        gate = (1 - w[:, None]) * (1 + raw.tanh())
        token = _active_condition.set((self._owner, bias.reshape(len(w), -1, dim),
                                       (gamma, beta, gate)))
        try:
            yield
        finally:
            _active_condition.reset(token)


def make_student(reference, *, conditioned=True):
    if not conditioned:
        return copy.deepcopy(reference).eval().requires_grad_(True)
    if isinstance(reference, GPT2RecModel):
        return RT22ConditionalGPT2(reference).eval()
    return RT22ConditionalTiger(reference, head_conditioning=True).eval()


def condition(model, omega):
    return model.decoder_condition(omega) if hasattr(model, "decoder_condition") else nullcontext()


def _base(model):
    return getattr(model, "base", model)


@dataclass
class _GPTState:
    past: DynamicCache
    mask: torch.Tensor
    logits: torch.Tensor  # [users, paths, vocabulary]; includes specials for archive scoring


def encode(model, batch):
    base = _base(model)
    if not isinstance(base, GPT2RecModel):
        return base.cache_history_encoding(batch)
    prefix, mask = base._prefix(batch)
    if prefix.size(1) + base._sem_id_len > base.config.n_positions:
        raise ValueError("Prompt plus complete SID exceeds GPT-2 position capacity")
    output = base.model.transformer(input_ids=prefix, attention_mask=mask,
                                    position_ids=base._position_ids(mask), use_cache=True)
    return _GPTState(output.past_key_values, mask, base.model.lm_head(output.last_hidden_state[:, -1:].contiguous()))


def _branch(base, state, parents, tokens):
    """Select ranked parent paths and append one or several tokens to each fresh cache."""
    b, width, length = tokens.shape
    old_width = state.logits.size(1)
    row = (parents + torch.arange(b, device=tokens.device)[:, None] * old_width).flatten()
    cache = DynamicCache((layer.keys.index_select(0, row), layer.values.index_select(0, row))
                         for layer in state.past.layers)
    old_mask = state.mask.index_select(0, row)
    mask = torch.cat((old_mask, old_mask.new_ones((b * width, length))), -1)
    out = base.model(input_ids=tokens.reshape(b * width, length), attention_mask=mask,
                     position_ids=base._position_ids(mask)[:, -length:], past_key_values=cache,
                     use_cache=True)
    return out, mask


def _advance(base, state, parents, token):
    output, mask = _branch(base, state, parents, token.unsqueeze(-1))
    return _GPTState(output.past_key_values, mask, output.logits.reshape(*parents.shape, -1))


def candidate_logits(model, state, tokens):
    base = _base(model)
    if not isinstance(base, GPT2RecModel):
        return base.candidate_token_logits(state, candidate_token_ids=tokens)
    b, count, length = tokens.shape
    first = state.logits[:, :, :base._semantic_vocab_size].expand(-1, count, -1).unsqueeze(2)
    if length == 1:
        return first
    parents = tokens.new_zeros((b, count))
    output, _ = _branch(base, state, parents, tokens[:, :, :-1])
    remainder = output.logits[:, :, :base._semantic_vocab_size].reshape(b, count, length - 1, -1)
    return torch.cat((first, remainder), dim=2)


def valid_logp(model, state, trie, history, items):
    base = _base(model)
    if (items < 1).any() or (items > trie.n).any():
        raise ValueError("Candidate IDs must refer to catalog items")
    blocked = (items.unsqueeze(-1) == history.unsqueeze(1)).any(-1)
    if torch.is_grad_enabled() and blocked.any():
        raise ValueError("Training candidates must be eligible")
    if not isinstance(base, GPT2RecModel):
        lp = tiger_logp(base, state, trie, history, items)
    else:
        logits = candidate_logits(model, state, trie.tokens[items])
        selected, _, _ = trie.transitions(logits, items, history, strict=torch.is_grad_enabled())
        lp = selected.sum(-1)
    return lp.masked_fill(blocked, -torch.inf)


@torch.no_grad()
def _draw(base, root, trie, excluded, draws, temperature, generator):
    b = len(excluded)
    state = root
    nodes = excluded.new_zeros((b, draws))
    parents = nodes
    for depth, (child_table, token_table) in enumerate(zip(trie.children, trie.edge_tokens)):
        children, labels = child_table[nodes], token_table[nodes]
        eligible = trie.eligible(depth, children, excluded)
        logits = state.logits.expand(-1, draws, -1).gather(-1, labels).float() / temperature
        probabilities = logits.masked_fill(~eligible, -torch.inf).softmax(-1)
        choice = torch.multinomial(probabilities.flatten(0, 1), 1, generator=generator).reshape(b, draws, 1)
        nodes = children.gather(-1, choice).squeeze(-1)
        if depth + 1 < len(trie.children):
            token = labels.gather(-1, choice).squeeze(-1)
            state = _advance(base, state, parents, token)
            parents = torch.arange(draws, device=nodes.device).expand_as(nodes)
    return trie.leaf_items[nodes]


@torch.no_grad()
def policy_sample(model, state, trie, history, m):
    """Independent draws with replacement, leaving the shared differentiable prompt intact."""
    base = _base(model)
    if not isinstance(base, GPT2RecModel):
        return trie.policy_sample(base, state, history, m)
    return _draw(base, state, trie, history, m, 1.0, None)


@torch.inference_mode()
def decode(model, batch, trie, *, decoder, k=10, temperature=1.0, generator=None,
           normalized=True, exclude_history=True):
    """Rank eligible paths, or sequentially sample unique recommendations at serving time."""
    if decoder == "beam" and normalized is not True:
        raise ValueError("Beam requires eligible_children normalization")
    if k <= 0 or temperature <= 0 or decoder not in ("beam", "sample"):
        raise ValueError("Invalid decoder, k or temperature")
    base = _base(model)
    if not isinstance(base, GPT2RecModel):
        if not exclude_history:
            # Cache the real history before clearing item exclusions for archive evaluation.
            batch = dict(encode(model, batch), history_mask=torch.zeros_like(batch["history_mask"]))
        return tiger_decode(base, batch, trie, decoder=decoder, k=k, temperature=temperature,
                            generator=generator, normalized=normalized)
    history = unique_history(batch)
    if not exclude_history:
        history = torch.zeros_like(history)
    if (len(trie.leaf_items) - history.ne(0).sum(1) < k).any():
        raise ValueError("Fewer eligible items than requested")
    state = encode(model, batch)
    if decoder == "sample":
        chosen = []
        for _ in range(k):
            item = _draw(base, state, trie, history, 1, temperature, generator)
            chosen.append(item)
            history = torch.cat((history, item), dim=1)
        return torch.cat(chosen, dim=1), None

    nodes = history.new_zeros((len(history), 1))
    scores = state.logits.new_zeros(nodes.shape, dtype=torch.float32)
    for depth, (child_table, token_table) in enumerate(zip(trie.children, trie.edge_tokens)):
        children, labels = child_table[nodes], token_table[nodes]
        eligible = trie.eligible(depth, children, history)
        logits = state.logits.float() / temperature
        logp = eligible_log_probs(logits.gather(-1, labels).masked_fill(~eligible, -torch.inf))
        candidates = (scores.unsqueeze(-1) + logp).flatten(1)
        scores, choice = candidates.topk(min(k, candidates.size(1)), dim=1)
        nodes = children.flatten(1).gather(1, choice).clamp_min(0)
        if depth + 1 < len(trie.children):
            state = _advance(base, state, choice // children.size(-1), labels.flatten(1).gather(1, choice))
    if not torch.isfinite(scores).all():
        raise ValueError("Beam returned fewer than k valid unique items")
    return trie.leaf_items[nodes], scores


def _traversal_plan(trie, chunk):
    """Static topology only; cache once for the full frozen evaluation split."""
    existing = getattr(trie, "_mor_full_traversal", None)
    if existing is not None and existing[0] == chunk:
        return existing[1]
    result = []
    for depth, child_table in enumerate(trie.children):
        count = child_table.size(0)
        edges = child_table >= 0
        # The SIDTrie numbers child nodes by lexicographically sorted (parent, token).
        parent_of_child = edges.nonzero()[:, 0]
        branching = (edges.sum(-1) > 1).nonzero().flatten()
        if depth:
            parent_of_item = trie.paths[depth - 1][1:]
            representatives = parent_of_item.new_full((count,), trie.n + 1)
            representatives.scatter_reduce_(0, parent_of_item,
                                             torch.arange(1, trie.n + 1, device=child_table.device),
                                             reduce="amin")
        else:
            representatives = child_table.new_ones(1)
        groups = []
        for parents in branching.split(chunk):
            if not parents.numel():
                continue
            table = child_table[parents]
            local, slot = (table >= 0).nonzero(as_tuple=True)
            groups.append((parents, trie.tokens[representatives[parents], :depth+1].contiguous(),
                           local, slot, table[local, slot]))
        result.append((parent_of_child, groups))
    trie._mor_full_traversal = chunk, result
    return result


@torch.inference_mode()
def exhaustive_logp(model, batch, trie, chunk=32):
    """Traverse all eligible leaves, computing a decoder distribution only at branching prefixes."""
    if chunk < 1:
        raise ValueError("Positive prefix chunk size required")
    state = encode(model, batch)
    history = unique_history(batch)
    b = len(history)
    mass = torch.zeros((b, 1), dtype=torch.float64, device=history.device)
    for depth, (parent_of_child, groups) in enumerate(_traversal_plan(trie, chunk)):
        child_mass = mass.index_select(1, parent_of_child)
        for parents, sid, local, slot, children_flat in groups:
            logits = candidate_logits(model, state, sid.expand(b, -1, -1))[:, :, -1].float()
            children = trie.children[depth][parents].expand(b, -1, -1).contiguous()
            allowed = trie.eligible(depth, children, history)
            labels = trie.edge_tokens[depth][parents].expand_as(children)
            edges = logits.gather(-1, labels).masked_fill(~allowed, -torch.inf)
            logp = edges.log_softmax(-1).masked_fill(~allowed, -torch.inf)
            child_mass[:, children_flat] += logp[:, local, slot]
        mass = child_mass
    # Histories below static singleton paths need masking only at the leaf; no
    # alternative edge exists at such a prefix. Non-singletons used eligible normalization.
    scores = mass.index_select(1, trie.paths[-1][1:])
    padded = torch.nn.functional.pad(scores, (1, 0), value=-torch.inf)
    padded.scatter_(1, history, -torch.inf)
    return padded[:, 1:]
