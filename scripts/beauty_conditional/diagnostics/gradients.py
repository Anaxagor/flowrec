"""Offline preference diagnostics. No optimizer step or parameter .grad updates."""

import torch

from scripts.beauty_conditional import classic_full as c


def gradient_alignment(model, sft, aux, weight):
    """Return norms and cosine by module on the same batch, including detached paths."""
    groups = {"first": model.conditioner[0], "last": model.conditioner[-1], "base": model.base}
    params = {name: [p for p in module.parameters() if p.requires_grad] for name, module in groups.items()}
    active = [p for group in params.values() for p in group]

    def grad(loss):
        if not loss.requires_grad:
            return dict.fromkeys(active)
        return dict(zip(active, torch.autograd.grad(loss, active, retain_graph=True, allow_unused=True)))

    a, b = grad(sft), grad(weight * aux)
    result = {}
    for name, group in params.items():
        aa = sum((a[p].float().square().sum() for p in group if a[p] is not None), 0.0)
        bb = sum((b[p].float().square().sum() for p in group if b[p] is not None), 0.0)
        ab = sum(
            ((a[p].float() * b[p].float()).sum() for p in group if a[p] is not None and b[p] is not None),
            0.0,
        )
        aa, bb, ab = map(float, (aa, bb, ab))
        result[name] = dict(
            sft=aa**0.5,
            weighted_aux=bb**0.5,
            total=max(0.0, aa + bb + 2 * ab) ** 0.5,
            cosine=ab / (aa * bb) ** 0.5 if aa * bb else None,
        )
    return result


@torch.inference_mode()
def linear_response(m, inp, trie, val, dev):
    """Probe the raw additive conditioner and the first SID decision on validation batches."""
    if m.training or m.injection != "decoder_additive" or m.encoding != "raw":
        raise ValueError("This shift diagnostic requires decoder_additive / raw in eval mode")
    v = inp.novelty[1:].to(dev)
    bias = m.conditioner(torch.tensor([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]], device=dev)).view(
        3, m.num_decoder_layers, -1
    )
    shift = (bias[2] - bias[0]).norm(dim=-1)
    rows = []
    for data in val:
        b = c._move(data, dev)
        hist = c.unique_history(b)
        it = b["target_item_ids"].reshape(-1, 1)
        x = c.teacher_scores(inp.teacher, b)
        hidden = []

        def record(layer, args):
            hidden.append(args[0].detach()[:, 0].norm(dim=-1))

        handles = [block.register_forward_pre_hook(record) for block in m.model.decoder.block]

        def logits(w):
            return m.candidate_token_logits(dict(b, omega=w), candidate_token_ids=trie.tokens[it])[:, 0, 0]

        try:
            mid = logits(0.5)
        finally:
            for h in handles:
                h.remove()
        lo, hi = logits(0.0), logits(1.0)
        hook = m.conditioner.register_forward_hook(lambda mod, a, o: torch.zeros_like(o))
        try:
            off = logits(0.5)
        finally:
            hook.remove()
        tok, ch, valid = trie.branches(0, torch.zeros_like(it), hist)

        def prob(z):
            return z.gather(1, tok[:, 0]).masked_fill(~valid[:, 0], -torch.inf).softmax(-1)

        def target(w):
            q = c.curriculum_target(x, v, hist, x.new_full((len(x),), w), "linear", 8)
            mass = q.new_zeros((len(x), trie.edges[0][2].numel()))
            mass.scatter_add_(1, trie.paths[0][1:].expand_as(q), q)
            return mass.gather(1, ch[:, 0]).masked_fill(~valid[:, 0], 0)

        a, bp = prob(lo), prob(hi)
        t, u = target(0.0), target(1.0)

        def tv(p, q):
            return 0.5 * (p - q).abs().sum(1)

        def ce(t, p):
            return -(t * p.double().clamp_min(1e-35).log()).sum(1)

        row = dict(
            root_tv=tv(a, bp),
            teacher_tv=tv(t, u),
            root_argmax_change=(a.argmax(1) != bp.argmax(1)).float(),
            root_mid_off_tv=tv(prob(mid), prob(off)),
            centered_logit_rms=(hi - lo).std(dim=-1, correction=0),
            ce_gain_0=ce(t, bp) - ce(t, a),
            ce_gain_1=ce(u, a) - ce(u, bp),
            hidden=torch.stack(hidden, dim=1),
        )
        rows.append(row)
    if not rows:
        raise ValueError("Validation batches are empty")
    stats = {k: torch.cat([r[k] for r in rows]).mean(0) for k in rows[0]}
    stats.update(
        relative_shift=shift / stats["hidden"],
        mid_relative=bias[1].norm(dim=-1) / stats["hidden"],
        shift=shift,
    )
    return {k: x.tolist() for k, x in stats.items()}
