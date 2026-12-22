"""Pilot 2.2 uses a stratified, fixed-count proposal and its exact balance-mixture mass."""
from __future__ import annotations

import math

import torch

from scripts.beauty_conditional.rt21_losses import valid_logp
from scripts.beauty_conditional.train import teacher_scores, unique_history

METHODS = ("vg_sas", "vg_self", "grpo_mix", "snis_ce")


def _tail_index(inputs, trie):
    # This is fixed catalog metadata. Online training only looks up history and sampled IDs.
    cache = getattr(trie, "_rt22_tail_index", None)
    if cache is None:
        mask = inputs.tail.to(device=trie.tokens.device, dtype=torch.bool)
        if mask.shape != (trie.n + 1,) or mask[0]:
            raise ValueError("Tail membership must use one-based internal item IDs")
        ids = mask.nonzero().flatten()
        rank = torch.zeros_like(mask, dtype=torch.long)
        rank[ids] = torch.arange(1, len(ids) + 1, device=ids.device)
        cache = (ids, rank)
        trie._rt22_tail_index = cache
    return cache


def _uniform_tail(history, ids, rank):
    blocked = rank[history].sort(1).values
    counts = len(ids) - blocked.ne(0).sum(1)
    if (counts <= 0).any():
        raise ValueError("An example has no eligible tail item")
    draw = (torch.rand(len(counts), device=history.device, dtype=torch.float64) * counts).long() + 1
    for excluded in blocked.unbind(1):
        draw += (excluded > 0) & (draw >= excluded)
    return ids[draw - 1], counts


def _eligible(ids, history, n):
    return (ids > 0) & (ids <= n) & (ids[:, :, None] != history[:, None, :]).all(-1)


@torch.no_grad()
def proposal(model, encoded, inputs, trie, batch, history, method, teacher, joint):
    if method not in METHODS:
        raise ValueError(f"Unknown proposal {method}")
    self_mode = method == "vg_self"
    if joint is None or (not self_mode and teacher is None):
        raise ValueError("Missing precomputed anchor")
    fixed = [joint] if self_mode else [joint, teacher]
    fixed = torch.stack([x.to(history.device).reshape(-1) for x in fixed], 1)
    if fixed.size(0) != len(history) or not _eligible(fixed, history, trie.n).all():
        raise ValueError("Ineligible precomputed anchor")
    gold = batch["target_item_ids"].reshape(-1, 1)
    gold_ok = _eligible(gold, history, trie.n)
    num_policy = 5 if self_mode else 4
    policy = trie.policy_sample(model.base, encoded, history, num_policy)
    if not gold_ok.all():
        gold = torch.where(gold_ok, gold, trie.uniform_sample(history, 1))
    counts = trie.n - history.ne(0).sum(1)
    if self_mode:
        tail_ids, tail_rank = _tail_index(inputs, trie)
        uniform, tail_count = _uniform_tail(history, tail_ids, tail_rank)
        uniform = uniform[:, None]
    else:
        uniform = trie.uniform_sample(history, 1)
    items = torch.cat([policy, fixed, gold, uniform], 1)
    # Each entry contributes probability for *one slot*. All slots that can
    # yield this item must contribute, even if the same item was drawn twice.
    atoms = (items[:, :, None] == fixed[:, None, :]).sum(-1)
    atoms += (items == gold) & gold_ok
    if self_mode:
        exploratory_mass = (tail_rank[items] != 0).double() / tail_count[:, None]
    else:
        exploratory_mass = counts.double().reciprocal()[:, None]
    fallback = (~gold_ok).double() / counts[:, None]
    return items, num_policy, atoms.double() + exploratory_mass + fallback, (~gold_ok).sum()


def log_mixture(old_logp, n_policy, fixed_and_uniform_mass):
    """Fixed-count balance heuristic: q(i) = [nπ π_old(i) + sum other slot masses(i)] / 8."""
    return torch.logaddexp(old_logp.detach().double() + math.log(n_policy),
                           fixed_and_uniform_mass.detach().double().log()) - math.log(8)


def objective(policy_logp, log_u, log_q, method):
    log_u, log_q = log_u.detach(), log_q.detach()
    weights = (log_u - log_q).softmax(1)
    old = policy_logp.detach()
    importance = (old - log_q).exp()
    if method in ("vg_sas", "vg_self"):
        loss = (policy_logp - log_u).var(1, unbiased=True).mean()
    elif method == "snis_ce":
        loss = -(weights * policy_logp).sum(1).mean()
    elif method == "grpo_mix":
        adv = (log_u - log_u.mean(1, keepdim=True)) / log_u.std(1, unbiased=False, keepdim=True).clamp_min(1e-8)
        ratio = (policy_logp - old).exp()
        loss = -(importance * torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv)).mean()
    else:
        raise ValueError(f"Unknown objective {method}")
    return loss, weights, importance


def rt22_loss(model, ref, inputs, trie, batch, omega, method, teacher=None, joint=None):
    if model.training or ref.training:
        raise ValueError("Disable dropout for both policies")
    history = unique_history(batch)
    w = omega.reshape(-1, 1)
    if w.size(0) != len(history) or not ((w >= 0) & (w <= 1)).all():
        raise ValueError("Supply one omega in [0,1] per example")
    with model.decoder_condition(omega):
        encoded = model.encoded_batch(dict(batch, omega=omega))
        with torch.profiler.record_function("rt_sampled_proposal"):
            items, n_policy, other_mass, fallback = proposal(
                model, encoded, inputs, trie, batch, history, method, teacher, joint)
        with torch.profiler.record_function("rt_sampled_policy"):
            lp = valid_logp(model.base, encoded, trie, history, items)
    with torch.no_grad(), torch.profiler.record_function("rt_sampled_reward"):
        log_ref = valid_logp(ref, ref.cache_history_encoding(batch), trie, history, items)
        log_v = inputs.novelty[items].double().clamp_min(1e-6).log()
        log_u = log_ref + 8*(1-w)*log_v
        log_q = log_mixture(lp, n_policy, other_mass)
    loss, weights, importance = objective(lp, log_u, log_q, method)
    with torch.no_grad():
        ordered = items.sort(1).values
        repeated = (ordered[:, 1:] == ordered[:, :-1]).sum(1).float() / 8
        residual = lp-log_u
        ess = weights.square().sum(1).reciprocal()
        stats = {"mean_log_u":log_u.mean(), "mean_log_pi_sft":log_ref.mean(),
                 "mean_valid_log_pi":lp.mean(), "mean_residual_variance":residual.var(1, unbiased=True).mean(),
                 "duplicate_fraction":repeated.mean(), "max_abs_residual":residual.abs().max(),
                 "mean_log_q_prop":log_q.mean(), "ess":ess.mean(), "min_ess":ess.min(),
                 "max_weight":weights.max(), "mean_max_weight":weights.max(1).values.mean(),
                 "max_old_policy_importance":importance.max(), "gold_fallback_count":fallback}
        metrics = dict(zip(stats,torch.stack(list(stats.values())).tolist()))
        metrics["sampled_items_scored"] = items.numel()
    return loss, metrics


def sparse_sasrec_log_policy(teacher, batch, items, log_z):
    """Last-history dot products using only the sampled output embedding rows."""
    return teacher_scores(teacher, batch, items).double() - log_z[:, None]


def full_backbone_loss(model, ref, inputs, trie, batch, omega, method, anchors, sasrec_tilt=0.):
    """One eight-candidate group for the six full-backbone RT22 runs."""
    from .rt21_losses import rt21_proposal
    from .rt_losses import rt_objective

    if model.training or ref.training:
        raise ValueError('RT22 requires eval mode to disable dropout')
    history = unique_history(batch)
    w = omega.reshape(-1, 1)
    if len(w) != len(history) or not ((w >= 0) & (w <= 1)).all():
        raise ValueError('Expected one valid omega per history')
    with model.decoder_condition(omega):
        encoded = model.encoded_batch(batch)
        with torch.no_grad():
            if method == 'grpo_onpolicy':
                items = trie.policy_sample(model.base, encoded, history, 8)
            elif method == 'snis_ce':
                items = torch.cat((trie.policy_sample(model.base, encoded, history, 4),
                                   trie.uniform_sample(history, 4)), dim=1)
            else:
                teacher, joint = (('sft_top','sft_joint_top') if method == 'vargrad_self'
                                  else ('teacher_top','joint_top'))
                items = rt21_proposal(model, encoded, trie, batch, history, 'rt_vargrad',
                                      anchors[teacher], anchors[joint])
        lp = valid_logp(model.base, encoded, trie, history, items)
    with torch.no_grad():
        log_ref = valid_logp(ref, ref.cache_history_encoding(batch), trie, history, items)
        log_u = log_ref + 8*(1-w)*inputs.novelty[items].double().clamp_min(.05).log()
        if sasrec_tilt:
            if inputs.teacher.training:
                raise ValueError('SASRec dropout must be disabled')
            log_u += sasrec_tilt*w*sparse_sasrec_log_policy(inputs.teacher,batch,items,anchors['sasrec_log_z'])
    raw = (lp - log_u).var(-1, unbiased=True)
    if method in ('vargrad_sasrec','vargrad_self'):
        loss = (raw / (1 + 9*(1-omega).square())).mean()
    elif method == 'grpo_onpolicy':
        loss = rt_objective(lp,log_u,'rt_grpo')
    elif method == 'snis_ce':
        n_elig = trie.n - history.ne(0).sum(1)
        log_q = torch.logaddexp(lp.detach().double() + math.log(.5), (.5/n_elig.double()).log()[:,None])
        weights = (log_u - log_q).softmax(1)
        loss = -(weights*lp).sum(1).mean()
    else:
        raise ValueError(f'Unknown full-backbone RT22 method {method}')
    with torch.no_grad():
        def mean(mask):
            vals = raw[mask]
            return vals.mean().item() if vals.numel() else None
        ordered = items.sort(1).values
        metrics = dict(raw_var_mean=raw.mean().item(), raw_var_w1=mean(omega>=.9),
                       raw_var_mid=mean((omega>.1)&(omega<.9)), raw_var_w0=mean(omega<=.1),
                       duplicate_fraction=(ordered[:,1:] == ordered[:,:-1]).sum(1).float().mean().item()/8)
    return loss, metrics
