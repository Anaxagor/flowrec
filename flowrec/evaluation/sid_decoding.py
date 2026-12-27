"""Shared semantic-ID constraints, T5 attention blocks and eligible beam search."""
import numpy as np
import torch

from flowrec.models.sid_beam import eligible_log_probs


def unique_history(batch):
    hist = batch["history_item_ids"].masked_fill(~batch["history_mask"].bool(), 0).sort(1).values
    return torch.cat([hist[:, :1], hist[:, 1:].masked_fill(hist[:, :-1] == hist[:, 1:], 0)], dim=1)


class SIDTrie:
    """Dense outgoing edge lists per prefix. Leaves map to dataset item IDs 1..N."""

    def __init__(self, tokens, device):
        catalog = np.asarray(tokens.detach().cpu(), dtype=np.int64)
        if catalog.ndim != 2 or not catalog.size or (catalog < 0).any():
            raise ValueError("Empty or malformed SID table")

        def tensor(a):
            return torch.as_tensor(a, device=device)

        self.children, self.edge_tokens, self.sizes, self.paths = [], [], [], []
        parents = np.zeros(len(catalog), dtype=np.int64)
        for depth in range(catalog.shape[1]):
            edges, inverse, counts = np.unique(
                np.stack((parents, catalog[:, depth]), axis=1),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            widths = np.bincount(edges[:, 0])
            shape = (len(widths), int(widths.max()))
            children = np.full(shape, -1, dtype=np.int64)
            labels = np.zeros(shape, dtype=np.int64)
            positions = np.arange(len(edges)) - np.repeat(widths.cumsum() - widths, widths)
            children[edges[:, 0], positions] = np.arange(len(edges))
            labels[edges[:, 0], positions] = edges[:, 1]
            self.children.append(tensor(children))
            self.edge_tokens.append(tensor(labels))
            self.sizes.append(tensor(counts))
            self.paths.append(tensor(np.r_[0, inverse]))
            parents = inverse
        if len(edges) != len(catalog):
            raise ValueError("Distinct items share a SID")
        self.leaf_items = tensor(np.argsort(parents) + 1)

    def eligible(self, depth, children, excluded):
        # Count blocked leaves below each *visited* edge. The static trie is shared;
        # per-user state consists only of history and earlier recommendations.
        blocked = self.paths[depth][excluded].masked_fill(excluded == 0, -2).sort(1).values
        flat = children.flatten(1).contiguous()
        n_blocked = torch.searchsorted(blocked, flat, right=True) - torch.searchsorted(
            blocked, flat
        )
        return (children >= 0) & (self.sizes[depth][children] > n_blocked.reshape_as(children))


def packed_logits(model, encoded, prefixes, *, pack, last_only=False):
    hidden, mask = encoded
    batch, width, length = prefixes.shape
    # T5 uses relative position bias. Ten independent beams can share one copy
    # of the history K/V projection: isolate their causal attention blocks and
    # keep the within-beam relative distances unchanged.
    if pack < 1 or width % pack:
        raise ValueError("Invalid SID block size")
    groups = width // pack
    if groups > 1:
        hidden = hidden.repeat_interleave(groups, dim=0)
        mask = mask.repeat_interleave(groups, dim=0)
    self_mask = None
    has_prompt = getattr(model.model.decoder, "per_path_prompt", False)
    if pack > 1:
        # Each independent beam has its own prompt, invisible to SID scoring.
        span = length + int(has_prompt)
        pos = torch.arange(pack * span, device=prefixes.device)
        allowed = (pos[:, None] // span == pos[None, :] // span) & (
            pos[:, None] >= pos[None, :]
        )
        self_mask = hidden.new_zeros(allowed.shape).masked_fill(
            ~allowed, torch.finfo(hidden.dtype).min
        )
        self_mask = self_mask[None, None]
    states = model.model.decoder(
        input_ids=prefixes.reshape(batch * groups, pack * length),
        attention_mask=self_mask,
        encoder_hidden_states=hidden,
        encoder_attention_mask=mask,
        use_cache=False,
        return_dict=True,
        **({"beam_pack": pack} if has_prompt else {}),
    ).last_hidden_state
    if last_only:
        states = states[:, length - 1 :: length]
    if model.model.config.tie_word_embeddings:
        states = states * model.model.model_dim**-0.5
    logits = model.model.lm_head(states)
    if last_only:
        return logits.float().reshape(batch, width, -1)
    return logits.reshape(batch * width, length, -1)


def _logits(model, encoded, prefixes):
    pack = 10 if prefixes.size(1) % 10 == 0 else 1
    return packed_logits(model, encoded, prefixes, pack=pack, last_only=True)


@torch.inference_mode()
def decode(model, batch, trie, *, decoder, k=10, temperature=1.0, generator=None, normalized=True,
           num_beams=None, num_return_sequences=None):
    """Beam and sampling both normalize over eligible children."""
    if decoder == "beam" and normalized is not True:
        raise ValueError("Beam requires eligible_children normalization")
    return _decode(model, batch, trie, decoder=decoder, k=k, temperature=temperature,
                   generator=generator, num_beams=num_beams, num_return_sequences=num_return_sequences)


@torch.inference_mode()
def paired_beam(model, batch, trie, *, num_beams, num_return_sequences, temperature=1.0):
    """Validation ablation only. The old scoring rule cannot be requested in isolation."""
    if model.training:
        raise ValueError("Paired beam comparison requires model.eval()")
    return {
        mode: _decode(model, batch, trie, decoder="beam", k=num_return_sequences,
                      num_beams=num_beams, temperature=temperature, normalization=mode)
        for mode in ("eligible_children", "full_vocabulary")
    }


def _decode(model, batch, trie, *, decoder, k, temperature, generator=None, num_beams=None,
            num_return_sequences=None, normalization="eligible_children"):
    k = k if num_return_sequences is None else num_return_sequences
    width = k if num_beams is None else num_beams
    if decoder == "beam" and width < k:
        raise ValueError("num_beams must cover num_return_sequences")
    if temperature <= 0 or k <= 0 or decoder not in ("beam", "sample"):
        raise ValueError("Invalid decoder, k or temperature")
    encoded = model._history_encoder_outputs(batch)
    history = excluded = unique_history(batch)
    if ((history < 0) | (history > trie.leaf_items.numel())).any():
        raise ValueError("History outside the SID catalog")
    if (trie.leaf_items.numel() - excluded.ne(0).sum(1) < k).any():
        raise ValueError("Fewer eligible items than requested")
    device = history.device
    root = torch.full((len(history), 1, 1), model.decoder_start_token_id, device=device)
    root_logits = _logits(model, encoded, root) / temperature
    samples = []
    for _ in range(k if decoder == "sample" else 1):
        nodes = torch.zeros_like(root[:, :, 0])
        score = torch.zeros_like(nodes, dtype=torch.float)
        prefixes = root
        for depth, (child_table, token_table) in enumerate(zip(trie.children, trie.edge_tokens)):
            logits = root_logits if depth == 0 else _logits(model, encoded, prefixes) / temperature
            children, labels = child_table[nodes], token_table[nodes]
            eligible = trie.eligible(depth, children, excluded)
            if decoder == "sample":
                allowed = logits.gather(-1, labels).masked_fill(~eligible, -torch.inf)
                choice = torch.multinomial(allowed[:, 0].softmax(-1), 1, generator=generator)
                nodes = children[:, 0].gather(1, choice)
                token = labels[:, 0].gather(1, choice)
            else:
                if normalization == "full_vocabulary":
                    # Preserve mass lost to invalid and seen tokens. Never renormalize after masking.
                    logp = logits.log_softmax(-1).gather(-1, labels).masked_fill(~eligible, -torch.inf)
                else:
                    allowed = logits.gather(-1, labels).masked_fill(~eligible, -torch.inf)
                    logp = eligible_log_probs(allowed)
                candidates = (score.unsqueeze(-1) + logp).flatten(1)
                score, choice = candidates.topk(min(width, candidates.shape[1]), dim=1)
                parent = choice // children.shape[-1]
                nodes = children.flatten(1).gather(1, choice).clamp_min(0)
                token = labels.flatten(1).gather(1, choice)
                prefixes = prefixes.gather(
                    1, parent.unsqueeze(-1).expand(-1, -1, prefixes.shape[-1])
                )
            prefixes = torch.cat((prefixes, token.unsqueeze(-1)), dim=-1)
        items = trie.leaf_items[nodes]
        if decoder == "beam":
            items, score = items[:, :k], score[:, :k]
            if not torch.isfinite(score).all():
                raise ValueError("Beam returned fewer than k valid unique items")
            return items, score
        samples.append(items)
        excluded = torch.cat((excluded, items), dim=1)
    return torch.cat(samples, dim=1), None
