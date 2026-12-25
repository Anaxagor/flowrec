"""Beauty LOO pilot. Item IDs are one-based; candidate methods share one eligible trie."""
from __future__ import annotations

import argparse
import copy
import shutil
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from flowrec.models.sid_beam import eligible_log_probs
from scripts.beauty_conditional.evaluate import SIDTrie, evaluate_grid, hypervolume

OMEGAS = (0., .2, .4, .6, .8, 1.)
METHODS = ("db", "item_ce", "prefix_ce", "vargrad", "grpo")


class ConditionalTiger(nn.Module):
    """Keep TIGER intact so the bypass really executes its original encoder."""
    def __init__(self, base, *, conditional=True):
        super().__init__()
        self.base = base
        self.conditional = conditional
        self.bypass = True
        d = base.config.d_model
        self.prefix = nn.Sequential(nn.Linear(2, d), nn.Tanh(), nn.Linear(d, d)) if conditional else None

    @property
    def model(self):
        return self.base.model

    @property
    def decoder_start_token_id(self):
        return self.base.decoder_start_token_id

    @property
    def item_semantic_ids(self):
        return self.base.item_semantic_ids

    @property
    def config(self):
        return self.base.config

    def _history_encoder_outputs(self, batch):
        if self.bypass or not self.conditional:
            return self.base._history_encoder_outputs(batch)
        w = batch["omega"].reshape(-1)
        ids, mask = self.base._encoder_inputs(batch, w.numel())
        prefix = self.prefix(torch.stack([w, 1 - w], dim=-1))
        embeddings = torch.cat([prefix[:, None], self.model.get_input_embeddings()(ids)], dim=1)
        mask = torch.cat([mask.new_ones((w.numel(), 1)), mask], dim=1)
        return self.model.encoder(inputs_embeds=embeddings, attention_mask=mask).last_hidden_state, mask

    def forward(self, batch):
        if self.bypass or not self.conditional:
            return self.base(batch)
        from flowrec.models.base import RecModelOutput
        encoded = self.encoded_batch(batch)
        logits = self.base.candidate_token_logits(encoded, candidate_token_ids=batch["target_token_ids"][:, None],
                                                   candidate_token_mask=batch["target_token_mask"][:, None])
        return RecModelOutput(logits=logits[:, 0], extra={
            "encoder_last_hidden_state": encoded["_tiger_encoder_last_hidden_state"],
            "encoder_attention_mask": encoded["_tiger_encoder_attention_mask"],
        })

    def encoded_batch(self, batch):
        hidden, mask = self._history_encoder_outputs(batch)
        return dict(batch, _tiger_encoder_last_hidden_state=hidden, _tiger_encoder_attention_mask=mask)

    def candidate_token_logits(self, batch, *, candidate_token_ids):
        return self.base.candidate_token_logits(self.encoded_batch(batch), candidate_token_ids=candidate_token_ids)


def weighted_sft(logits, ids, mask, weights):
    loss = nn.functional.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
    return ((loss * mask).sum(1) / mask.sum(1).clamp_min(1) * weights).mean()


def unique_history(batch):
    hist = batch["history_item_ids"].masked_fill(~batch["history_mask"].bool(), 0).sort(1).values
    return torch.cat([hist[:, :1], hist[:, 1:].masked_fill(hist[:, :-1] == hist[:, 1:], 0)], dim=1)


@torch.no_grad()
def teacher_scores(teacher, batch, item_ids=None):
    """Bypass SASRec.score_items which scores the entire catalogue even for named candidates."""
    ids, mask = batch["history_item_ids"], batch["history_mask"].bool()
    hidden = teacher._encode_history(ids, mask)
    last = torch.arange(ids.size(1), device=ids.device).masked_fill(~mask, -1).max(dim=1).values
    if (last < 0).any():
        raise ValueError("SASRec requires a nonempty history")
    state = hidden[torch.arange(ids.size(0), device=ids.device), last]
    if item_ids is None:
        return state @ teacher.item_embedding.weight[1:].T
    return torch.bmm(teacher.item_embedding(item_ids), state.unsqueeze(-1)).squeeze(-1)


def log_components(scores, novelty, *, tau=8):
    return tau * nn.functional.logsigmoid(scores.double()).clamp_min(math.log(1e-6)), tau * novelty.double().clamp_min(1e-6).log()


def log_utility(rel, nov, omega, formulation, normalizers=None):
    w = omega.reshape(-1, 1).double()
    if formulation == "F3":
        zr, zv = normalizers.unbind(-1)
        return torch.logaddexp(w.log() + rel - zr[:, None], torch.log1p(-w) + nov - zv[:, None])
    if formulation not in ("F1", "F2"):
        raise ValueError("Unknown formulation")
    return w * rel + (1 - w) * nov


def eligible_mask(history, n):
    allowed = torch.ones((history.size(0), n + 1), dtype=torch.bool, device=history.device)
    allowed.scatter_(1, history, False)
    return allowed[:, 1:]


def dense_target(scores, novelty, history, omega, formulation, *, tau=8):
    rel, nov = log_components(scores, novelty[None], tau=tau)
    allowed = eligible_mask(history, novelty.numel())
    z = None
    if formulation == "F3":
        z = torch.stack([x.masked_fill(~allowed, -torch.inf).logsumexp(1) for x in (rel, nov)], dim=1)
    utility = log_utility(rel, nov, omega, formulation, z).masked_fill(~allowed, -torch.inf)
    return utility.softmax(dim=-1)


class EligibleTrie(SIDTrie):
    """Reuse the decoder topology but look up eligibility only below visited nodes."""
    def __init__(self, tokens, device):
        super().__init__(tokens, device)
        self.edges = list(zip(self.edge_tokens, self.children, self.sizes))
        self.tokens = nn.functional.pad(tokens, (0, 0, 1, 0)).to(device)
        self.n = tokens.size(0)

    def branches(self, depth, parents, history):
        edge, child_table, count = self.edges[depth]
        child = child_table[parents]
        tokens = edge[parents]
        blocked = self.paths[depth][history].masked_fill(history == 0, -2)
        # An action dies when all unique descendant items are blocked.
        used = (child.unsqueeze(-1) == blocked[:, None, None, :]).sum(-1)
        valid = child.ge(0) & count[child.clamp_min(0)].gt(used)
        return tokens.clamp_min(0), child.clamp_min(0), valid

    def transitions(self, logits, items, history, q=None, *, strict=True):
        if not strict and q is not None:
            raise ValueError("Non-strict mode is for scoring, not training")
        if ((items < 1) | (items > self.n)).any():
            raise ValueError("Candidate outside the SID catalog")
        if q is not None:
            q = q.detach()
        parents = torch.zeros_like(items)
        selected, targets, cross_entropies = [], [], []
        for d in range(len(self.edges)):
            tokens, child, valid = self.branches(d, parents, history)
            log_p = eligible_log_probs(logits[:, :, d].gather(-1, tokens).masked_fill(~valid, -torch.inf))
            truth = self.tokens[items, d, None]
            match = tokens.eq(truth) & valid
            missing = ~match.any(-1)
            if strict and missing.any():
                row, col = missing.nonzero()[0].tolist()
                raise ValueError(f"Forbidden SID row={row} item={items[row,col].item()} depth={d}")
            chosen = match.long().argmax(-1, keepdim=True)
            selected.append(log_p.gather(-1, chosen).squeeze(-1).masked_fill(missing, -torch.inf))
            if q is not None:
                # Sum sibling masses independently in float64. Tiny leaves survive tau=8.
                masses = q.new_zeros((q.size(0), self.edges[d][2].numel()))
                masses.scatter_add_(1, self.paths[d][1:].expand_as(q), q)
                branch = masses.gather(1, child.flatten(1)).reshape_as(child).masked_fill(~valid, 0)
                mass = branch.sum(-1, keepdim=True)
                if not (mass > 0).all():
                    raise ValueError("Zero target mass at sampled SID prefix")
                branch = branch / mass
                targets.append(branch.gather(-1, chosen).squeeze(-1).log())
                cross_entropies.append(-(branch * log_p.masked_fill(~valid, 0)).sum(-1))
            parents = child.gather(-1, chosen).squeeze(-1)
        return tuple(torch.stack(v, -1) if v else None for v in (selected, targets, cross_entropies))

    @torch.no_grad()
    def policy_sample(self, base, encoded, hist, m):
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


def _timestamp(device):
    if device.type == "cuda":
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event
    return time.perf_counter()


def _seconds(start, end):
    return start.elapsed_time(end) / 1000 if isinstance(start, torch.cuda.Event) else end - start


def losses(model, inputs, trie, batch, *, formulation, method, omega, group_size, normalizers=None, reward_clock=None):
    history = unique_history(batch)
    encoded = model.encoded_batch(dict(batch, omega=omega))
    q = None
    if method in ("vargrad", "grpo"):
        with torch.profiler.record_function("pilot_sampled_proposal"):
            if method == "vargrad":
                items = trie.uniform_sample(history, group_size)
            else:
                items = trie.policy_sample(model.base, encoded, history, group_size)
        if reward_clock is not None:
            reward_clock.append(_timestamp(history.device))
        with torch.profiler.record_function("pilot_sampled_reward"):
            rel, nov = log_components(teacher_scores(inputs.teacher, batch, items), inputs.novelty[items])
            utility = log_utility(rel, nov, omega, formulation, normalizers)
    else:
        if reward_clock is not None:
            reward_clock.append(_timestamp(history.device))
        with torch.profiler.record_function("pilot_dense_reward"):
            q = dense_target(teacher_scores(inputs.teacher, batch), inputs.novelty[1:], history, omega, formulation)
    if reward_clock is not None:
        reward_clock.append(_timestamp(history.device))
    if q is not None:
        items = torch.multinomial(q, group_size, replacement=True) + 1
    with torch.profiler.record_function("pilot_loss"):
        paths = torch.cat([batch["target_token_ids"][:, None], trie.tokens[items]], dim=1)
        logits = model.base.candidate_token_logits(encoded, candidate_token_ids=paths)
        weights = torch.ones_like(omega) if formulation == "F1" else omega
        sft = weighted_sft(logits[:, 0], batch["target_token_ids"], batch["target_token_mask"], weights)
        lp, target, ce = trie.transitions(logits[:, 1:], items, history, q if method in ("db", "prefix_ce") else None)
        if method == "db":
            aux = (lp - target).square().mean()
        elif method == "prefix_ce":
            aux = ce.mean()
        elif method == "item_ce":
            aux = -lp.sum(-1).mean()  # unbiased MC CE under catalogue-normalized q
        elif method == "vargrad":
            aux = (lp.sum(-1) - utility).var(dim=1, unbiased=True).mean()
        elif method == "grpo":
            advantage = (utility - utility.mean(1, keepdim=True)) / utility.std(1, unbiased=False, keepdim=True).clamp_min(1e-8)
            logp = lp.sum(-1)
            ratio = (logp - logp.detach()).exp()  # one on-policy update per fresh group; old policy held fixed
            aux = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).mean()
        else:
            raise ValueError(f"Unknown method {method}")
    return sft, aux


def _write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def model_preflight(inputs, output_path, *, device="cpu", seed=42):
    """Check the verified checkpoint and one reproducible pair of validation histories."""
    from scripts.beauty_conditional.evaluate import decode

    torch.manual_seed(seed)
    dm = inputs.dm
    dm_loader = dm.val_dataloader()
    small = DataLoader(dm_loader.dataset, batch_size=2, collate_fn=dm_loader.collate_fn)
    batch = _move(next(iter(small)), device)
    base = inputs.model.to(device).eval()
    model = ConditionalTiger(base).to(device).eval()
    target = batch["target_token_ids"][:, None]
    trie = EligibleTrie(inputs.tokens, device)
    teacher = inputs.teacher.to(device).eval()
    with torch.no_grad():
        direct = base(batch).logits
        bypass_logits = model.candidate_token_logits(batch, candidate_token_ids=target)[:, 0]
        if not torch.equal(direct, bypass_logits):
            raise AssertionError("Bypass changed TIGER logits")
        direct_beam, _ = decode(base, batch, trie, decoder="beam")
        bypass_beam, _ = decode(model, batch, trie, decoder="beam")
        if not torch.equal(direct_beam, bypass_beam):
            raise AssertionError("Bypass changed TIGER top-10")
        actual = teacher_scores(teacher, batch, direct_beam)
        expected = teacher(batch).scores.gather(1, direct_beam)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    model.bypass = False
    def conditioned(w):
        return model.candidate_token_logits(dict(batch, omega=torch.full((len(target),),w,device=device)),
                                            candidate_token_ids=target)[:, 0]
    with torch.no_grad():
        delta = (conditioned(1.) - conditioned(0.)).abs().max().item()
    conditioned_logits = conditioned(.5)
    sft = weighted_sft(conditioned_logits, target[:, 0], batch["target_token_mask"],
                       torch.ones(len(target),device=device))
    grad = _norm(sft, list(model.prefix.parameters()))
    if not math.isfinite(delta) or delta <= 0:
        raise AssertionError("No influence of omega at fixed history")
    result = dict(seed=seed, input_manifest_sha256=inputs.manifest_sha256, users=batch["user_ids"].tolist(),
                  bypass_logits_bitwise_equal=True, bypass_beam10_equal=True, max_abs_omega_logit_delta=delta,
                  prefix_gradient_norm=grad, teacher_sampled_max_abs_delta=(expected-actual).abs().max().item(),
                  beam10_internal_ids=direct_beam.tolist(), device=str(device))
    _write(Path(output_path), result)
    return result


def _indices(n, b, steps, seed):
    if n < b:
        raise ValueError(f"{b} distinct calibration/training examples required, found {n}")
    g = torch.Generator().manual_seed(seed)
    result = []
    while len(result) < steps:
        result.extend(torch.randperm(n, generator=g).split(b)[:n // b])
    return result[:steps]


def _norm(loss, parameters, retain_graph=False):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph)
    norm = torch.stack([x.detach().norm().double() for x in gradients]).norm().item()
    if not math.isfinite(norm) or norm <= 0:
        raise FloatingPointError(f"Zero or non-finite calibration gradient {norm}")
    return norm


def selection(rows):
    beam = [r for r in rows if r["decoder"] == "beam"]
    hv = hypervolume([(r["ndcg"], r["novelty"]) for r in beam])
    tails = [r["tail_ndcg"] for r in beam if r["tail_ndcg"] is not None]
    return hv, sum(tails) / len(tails) if tails else None


def load_checkpoint(base_tiger, path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = ConditionalTiger(copy.deepcopy(base_tiger).cpu(), conditional=payload["fixed_omega"] is None)
    model.load_state_dict(payload["model"], strict=True)
    model.bypass = False
    return model.to(device).eval()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_run(inputs, run_dir, *, formulation, method, seed, steps, batch_size, validate_every,
              group_size, lr, validation_seed=42, calibration_seed=1742, fixed_omega=None,
              device="cuda", eval_batch_size=16, validation_limit=None, hv_tolerance=1e-5,
              weight_decay=0.01, max_grad_norm=0.5):
    """A fresh model per call. validation_limit counts users and is reserved for smoke runs."""
    from flowrec.data.indexed_batches import create_indexed_parts
    from flowrec.evaluation.topk_recommendations import sha256_file

    if method not in METHODS or formulation not in ("F1", "F2", "F3"):
        raise ValueError("Invalid pilot method or formulation")
    if min(steps, batch_size, validate_every, eval_batch_size) < 1 or group_size < 2:
        raise ValueError("Positive budgets and M>=2 required")
    if fixed_omega is not None and (method != "vargrad" or not 0 < fixed_omega < 1):
        raise ValueError("Fixed baselines require VarGrad and an interior omega")
    if lr <= 0 or hv_tolerance < 0 or (validation_limit is not None and validation_limit < 1):
        raise ValueError("Invalid learning rate, tolerance or validation subset")
    settings = {k: v for k, v in locals().copy().items() if isinstance(v, (int, float, str)) or v is None}
    run_dir, device = Path(run_dir), torch.device(device)
    run_dir.mkdir(parents=True, exist_ok=True)
    if any((run_dir / name).exists() for name in ("config.json", "last.pt", "best.pt")):
        raise FileExistsError(f"Pilot run already exists at {run_dir}")
    _write(run_dir / "config.json", dict(settings, input_manifest_sha256=getattr(inputs,"manifest_sha256",None),
          exact_rho=1, tau=8, calibration_examples="5 x 32 with omega=.5", dropout_in_optimization=False,
          selection="Beam HV; prefer higher mean Tail NDCG within hv_tolerance of maximum seen HV",
          vargrad_proposal="independent uniform eligible items with replacement",
          item_ce="M independent draws from exact q; negative mean summed constrained SID log probability",
          grpo="fresh on-policy group, log unnormalized geometric utility or log normalized mixture, group population SD, one clipped-ratio update"))
    torch.manual_seed(seed)
    model = ConditionalTiger(copy.deepcopy(inputs.model), conditional=fixed_omega is None).to(device).eval()
    model.bypass = False
    inputs.teacher.to(device).eval().requires_grad_(False)
    inputs.novelty = inputs.novelty.to(device)
    trie_start = time.perf_counter()
    trie = EligibleTrie(inputs.tokens, device)
    _sync(device)
    trie_seconds = time.perf_counter() - trie_start
    dataset, collate = create_indexed_parts(inputs.dm, None)
    n = len(dataset)
    calibration = _indices(n, 32, 5, calibration_seed)
    schedule = _indices(n, batch_size, steps, seed)
    z = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    start = time.perf_counter()
    if method in ("vargrad", "grpo") and formulation == "F3":
        # Only the input histories in this experiment need catalog-dependent normalizers.
        # Save row IDs, provenance, wall time and normalizers separately from sparse training.
        rows = torch.cat(calibration + schedule).unique()
        z = torch.full((n, 2), torch.nan, dtype=torch.float64)
        with torch.no_grad():
            for idx in rows.split(32):
                batch = _move(collate(idx.tolist()), device)
                rel, nov = log_components(teacher_scores(inputs.teacher, batch), inputs.novelty[None, 1:])
                allowed = eligible_mask(unique_history(batch), trie.n)
                z[idx] = torch.stack([v.masked_fill(~allowed, -torch.inf).logsumexp(1) for v in (rel, nov)], 1).cpu()
        torch.save(dict(indices=rows, log_normalizers=z[rows], input_manifest=getattr(inputs,"manifest_sha256",None)),
                   run_dir / "normalizers.pt")
    _sync(device)
    reward_prep_seconds = time.perf_counter() - start
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)

    def components(indices, omega_value, *, profiling=False, reward_clock=None):
        batch = _move(collate(indices.tolist()), device)
        omega = torch.rand(len(indices), device=device) if omega_value is None else torch.full(
            (len(indices),), float(omega_value), device=device)
        kwargs = dict(formulation=formulation, method=method, omega=omega, group_size=group_size,
                      normalizers=None if z is None else z[indices].to(device), reward_clock=reward_clock)
        if not profiling:
            return losses(model, inputs, trie, batch, **kwargs)
        # Inspect actual operators and shapes underneath the sparse proposal, reward, and loss.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profiler:
            result = losses(model, inputs, trie, batch, **kwargs)
        profile = {}
        for op in profiler.events():
            scope = op.cpu_parent
            while scope is not None and not scope.name.startswith("pilot_"):
                scope = scope.cpu_parent
            if scope is None or scope.name not in ("pilot_sampled_proposal", "pilot_sampled_reward", "pilot_loss"):
                continue
            profile.setdefault(scope.name, set()).add((op.name, str(op.input_shapes)))
            for shape in op.input_shapes:
                if isinstance(shape, (tuple,list)) and len(shape) >= 2 and shape[0] in (len(indices),len(indices)*group_size) and shape[1] in (trie.n,trie.n+1):
                    raise AssertionError(f"Per-history catalog tensor {shape} in {scope.name} / {op.name}")
        if len(profile) != 3:
            raise RuntimeError(f"Incomplete catalog-free profile scopes {list(profile)}")
        _write(run_dir / "sampled_profile.json", dict(shapes={k: sorted(v) for k,v in profile.items()},
               M=group_size, catalogue_items=trie.n, separate_catalog_normalizer=z is not None))
        return result

    torch.manual_seed(calibration_seed)
    norms = []
    calibration_start = time.perf_counter()
    for i, idx in enumerate(calibration):
        sft, aux = components(idx, .5, profiling=i == 0 and method == "vargrad")
        norms.append(dict(sft=_norm(sft, parameters, True), aux=_norm(aux, parameters)))
    lam = sum(row["sft"] for row in norms) / sum(row["aux"] for row in norms)
    _sync(device)
    calibration_seconds = time.perf_counter() - calibration_start
    _write(run_dir / "calibration.json", dict(seed=calibration_seed, rho=1., omega=.5, batch_size=32,
           indices=[i.tolist() for i in calibration], grad_norms=norms, lambda_aux=lam,
           estimator="ratio of arithmetic mean L2 gradient norms", seconds=calibration_seconds))
    torch.manual_seed(seed)
    loader = inputs.dm.val_dataloader()
    size = len(loader.dataset) if validation_limit is None else min(validation_limit, len(loader.dataset))
    val_loader = DataLoader(loader.dataset, sampler=range(size), collate_fn=loader.collate_fn,
                            batch_size=eval_batch_size, num_workers=0)
    history, validations = [], []
    eval_seconds = 0.
    train_seconds, reward_seconds = [], []
    # Keep only candidate checkpoints still within the tolerance of the running best HV.
    # An earlier near-tie may leave that window after a later validation.
    candidates = []
    for step, indices in enumerate(schedule, 1):
        _sync(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        events = []
        sft, aux = components(indices, fixed_omega, reward_clock=events)
        total = sft + lam * aux
        total.backward()
        grad = nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        _sync(device)
        train_seconds.append(time.perf_counter() - start)
        reward_seconds.append(_seconds(*events))
        history.append(dict(step=step, sft=sft.item(), auxiliary=aux.item(), loss=total.item(),
                            gradient_norm=grad.item(), seconds=train_seconds[-1]))
        if step % validate_every and step != steps:
            continue
        payload = dict(step=step, model=model.state_dict(), formulation=formulation, method=method,
                       fixed_omega=fixed_omega, seed=seed, lambda_aux=lam)
        tmp = run_dir / "last.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(run_dir / "last.pt")
        checkpoint = sha256_file(run_dir / "last.pt")
        start = time.perf_counter()
        rows = evaluate_grid(inputs, model, val_loader, run=run_dir.name, split="validation",
                             checkpoint=checkpoint, output_dir=run_dir / f"step-{step}",
                             omegas=(fixed_omega,) if fixed_omega is not None else OMEGAS, seed=validation_seed)
        _sync(device)
        eval_seconds += time.perf_counter() - start
        hv, tail = selection(rows)
        validations.append(dict(step=step, checkpoint=checkpoint, beam_hv=hv, beam_tail_ndcg=tail, rows=rows))
        max_hv = max(v["beam_hv"] for v in validations)
        candidates = [s for s in candidates if s["beam_hv"] >= max_hv - hv_tolerance]
        if hv >= max_hv - hv_tolerance:
            cand = run_dir / f".candidate-{step}.pt"
            shutil.copyfile(run_dir / "last.pt", cand)
            candidates.append(validations[-1])
        best = max(candidates, key=lambda x: (x["beam_tail_ndcg"] if x["beam_tail_ndcg"] is not None else -1,
                                              x["beam_hv"], -x["step"]))
        shutil.copyfile(run_dir / f".candidate-{best['step']}.pt", run_dir / "best.pt.tmp")
        (run_dir / "best.pt.tmp").replace(run_dir / "best.pt")
        survivors = {f".candidate-{x['step']}.pt" for x in candidates}
        for path in run_dir.glob(".candidate-*.pt"):
            if path.name not in survivors:
                path.unlink()
        _write(run_dir / "history.json", dict(steps=history, validation=validations))
    if sha256_file(run_dir / "best.pt") != best["checkpoint"]:
        raise RuntimeError("Selected validation and checkpoint hash disagree")
    for x in candidates:
        (run_dir / f".candidate-{x['step']}.pt").unlink()
    result = dict(best_checkpoint=str((run_dir / "best.pt").resolve()), checkpoint_sha256=best["checkpoint"],
                  best_step=best["step"], best_validation=best["rows"], beam_hv=best["beam_hv"],
                  beam_tail_ndcg=best["beam_tail_ndcg"], formulation=formulation, method=method, seed=seed,
                  fixed_omega=fixed_omega, validation_opportunities=len(validations),
                  benchmark=dict(optimizer_step_seconds=sum(train_seconds) / len(train_seconds),
                                 training_seconds=sum(train_seconds), evaluation_seconds=eval_seconds,
                                 calibration_seconds=calibration_seconds, trie_seconds=trie_seconds,
                                 reward_preparation_seconds=reward_prep_seconds,
                                 online_reward_seconds_per_step=sum(reward_seconds)/len(reward_seconds),
                                 gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None))
    _write(run_dir / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--formulation", choices=("F1","F2","F3"), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    for name in ("seed","steps","batch-size","validate-every","group-size"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--validation-seed", type=int, default=42)
    parser.add_argument("--calibration-seed", type=int, default=1742)
    parser.add_argument("--fixed-omega", type=float)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--validation-limit", type=int)
    args = vars(parser.parse_args())
    from scripts.beauty_conditional.inputs import load_inputs
    inputs = load_inputs(json.loads(args.pop("config").read_text()))
    print(json.dumps(train_run(inputs, **args)))


if __name__ == "__main__":
    main()
