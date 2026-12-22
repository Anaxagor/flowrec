"""Reward-tilted Beauty objectives. The reference always uses full-vocabulary TIGER probabilities."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.train import _move, _sync, eligible_mask, log_components, teacher_scores, unique_history


def top_novelty(novelty_order, history):
    # With H observed IDs, at least one of the first H+1 candidates is eligible.
    top = novelty_order[:history.shape[1] + 1]
    eligible = (top[None, :, None] != history[:, None, :]).all(-1)
    if not eligible.any(1).all():
        raise ValueError("No eligible novelty candidate")
    return top[eligible.long().argmax(1)]


def _row_hash(rows):
    return hashlib.sha256(rows.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def load_shortlist(inputs, directory, *, required_indices=None):
    """Authenticate saved train positions before using this shortlist on another host."""
    root = Path(directory)
    path = root / "shortlist.pt"
    meta = json.loads((root / "shortlist.json").read_text())
    if (meta["sha256"] != sha256_file(path) or meta["split"] != "train"
        or meta["input_manifest_sha256"] != inputs.manifest_sha256):
        raise ValueError("Shortlist checksum, source manifest or split mismatch")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    rows, top, order = saved["rows"], saved["teacher_top"], saved["novelty_order"]
    n, catalog = len(inputs.dm.train_dataset), len(inputs.tokens)
    required = torch.arange(n) if required_indices is None else torch.as_tensor(required_indices).flatten().cpu().long()
    if (top.shape != (n,) or order.shape != (catalog,) or saved["split"] != "train"
        or saved["input_manifest_sha256"] != inputs.manifest_sha256 or _row_hash(rows) != meta["train_rows_sha256"]
        or saved["train_rows_sha256"] != meta["train_rows_sha256"] or rows.numel() != meta["prepared_rows"]
        or (required < 0).any() or (required >= n).any() or (top[required] <= 0).any() or (top[required] > catalog).any()):
        raise ValueError("Shortlist does not cover required training examples")
    expected = inputs.novelty[1:].detach().cpu().argsort(descending=True, stable=True).add_(1)
    if not torch.equal(order, expected):
        raise ValueError("Novelty order disagrees with verified input features")
    return top, order, meta


@torch.no_grad()
def prepare_shortlist(inputs, indices, output_dir, *, device, batch_size=64):
    """Compute dense SASRec argmax offline on requested train histories; ties use minimum ID.

    The return is (full-length CPU teacher_top, CPU novelty_order, provenance). Row zero
    in teacher_top is a valid train position. An ID of zero marks an unprepared position.
    """
    dataset, collate = create_indexed_parts(inputs.dm, None)
    if indices is None:
        indices = torch.arange(len(dataset))
    rows = torch.as_tensor(indices, device="cpu", dtype=torch.long).flatten().unique(sorted=True)
    if batch_size < 1 or len(rows) == 0 or int(rows.min()) < 0 or int(rows.max()) >= len(dataset):
        raise ValueError("Invalid training subset or batch size")
    device = torch.device(device)
    rows_hash = _row_hash(rows)
    root = Path(output_dir)
    root.mkdir(exist_ok=True, parents=True)
    tag = "shortlist"
    path = root / (tag + ".pt")
    manifest = root / (tag + ".json")
    if manifest.is_file():
        return load_shortlist(inputs, root, required_indices=rows)

    teacher = inputs.teacher.to(device).eval()
    novelty_cpu = inputs.novelty[1:].detach().cpu()
    _sync(device)
    start = time.monotonic()
    order = torch.argsort(novelty_cpu, descending=True, stable=True).add_(1)
    novelty_order = order.to(device)
    top_teacher = torch.zeros(len(dataset), dtype=torch.long)
    top_v = torch.zeros_like(top_teacher)
    for idx in rows.split(batch_size):
        batch = _move(collate(idx.tolist()), device)
        history = unique_history(batch)
        scores = teacher_scores(teacher, batch)
        allowed = eligible_mask(history, order.numel())
        if not allowed.any(1).all():
            raise ValueError("Empty eligible SASRec support")
        # Raw-logit ordering avoids ties introduced by sigmoid saturation.
        top_teacher[idx] = scores.masked_fill(~allowed, -torch.inf).argmax(1).add_(1).cpu()
        top_v[idx] = top_novelty(novelty_order, history).cpu()
    _sync(device)
    seconds = time.monotonic() - start
    tmp = root / (tag + "." + uuid.uuid4().hex)
    torch.save(dict(teacher_top=top_teacher, novelty_top=top_v, novelty_order=order, rows=rows,
                    input_manifest_sha256=inputs.manifest_sha256, train_rows_sha256=rows_hash,
                    split="train"), tmp)
    tmp.replace(path)
    provenance = dict(path=str(path.resolve()), sha256=sha256_file(path), train_rows_sha256=rows_hash,
                      input_manifest_sha256=inputs.manifest_sha256, split="train", train_examples=len(dataset),
                      prepared_rows=len(rows), catalog_size=order.numel(), device=str(device), batch_size=batch_size,
                      dense_preparation_seconds=seconds, score_values_computed=len(rows)*order.numel(),
                      shortlist="Top eligible raw SASRec score and novelty; minimum internal item ID breaks ties",
                      eligibility="All catalog items except distinct items in the observed history")
    tmp.write_text(json.dumps(provenance, indent=2) + "\n")
    tmp.replace(manifest)
    return top_teacher, order, provenance


@torch.no_grad()
def reference_logp(ref, batch, paths):
    """B0b log π_SFT, including probability mass assigned to invalid vocabulary tokens."""
    encoded = ref.cache_history_encoding(batch)
    logits = ref.candidate_token_logits(encoded, candidate_token_ids=paths)
    return logits.float().log_softmax(-1).gather(-1, paths.unsqueeze(-1)).squeeze(-1).sum(-1)


@torch.no_grad()
def rt_proposal(model, encoded, trie, batch, history, method, teacher_top=None, novelty_order=None):
    if method == "rt_grpo":
        return trie.policy_sample(model.base, encoded, history, 8)
    if method != "rt_vargrad" or teacher_top is None or novelty_order is None:
        raise ValueError("rt_vargrad requires offline teacher IDs and novelty order")
    policy = trie.policy_sample(model.base, encoded, history, 4)
    gold = batch["target_item_ids"].reshape(-1)
    sas = teacher_top.to(history.device).reshape(-1)
    if sas.shape != gold.shape:
        raise ValueError("teacher_top must contain one prepared item ID per batch example")
    novelty = top_novelty(novelty_order[:history.shape[1] + 1].to(history.device), history)
    anchors = torch.stack([novelty, sas, gold], dim=1)
    if (anchors <= 0).any() or (anchors > trie.n).any() or (anchors[:, :, None] == history[:, None, :]).any():
        raise ValueError("Ineligible or missing mixed-proposal anchor")
    return torch.cat([policy, anchors, trie.uniform_sample(history, 1)], dim=1)


def rt_objective(policy_logp, log_u, method):
    """No gradients flow into the sampled items or the reference/utilities."""
    log_u = log_u.detach()
    if method == "rt_vargrad":
        return (policy_logp - log_u).var(1, unbiased=True).mean()
    if method != "rt_grpo":
        raise ValueError(f"Unknown RT method: {method}")
    advantage = (log_u - log_u.mean(1, keepdim=True)) / log_u.std(
        1, keepdim=True, unbiased=False).clamp_min(1e-8)
    # Fresh on-policy groups and one update. The PPO ratio equals one in the
    # forward pass; the detached old likelihood preserves the policy gradient.
    ratio = (policy_logp - policy_logp.detach()).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).mean()


def rt_loss(model, ref, inputs, trie, batch, omega, method, teacher_top=None, novelty_order=None):
    """One M=8 group per history. Caller keeps dropout disabled in policy and reference."""
    if model.training or ref.training or inputs.teacher.training:
        raise ValueError("RT estimators require eval mode for policy, reference and SASRec")
    history = unique_history(batch)
    w = omega.reshape(-1, 1)
    if w.size(0) != len(history) or not torch.all((w >= 0) & (w <= 1)):
        raise ValueError("omega must contain one value in [0,1] per example")
    with model.decoder_condition(omega):
        encoded = model.encoded_batch(dict(batch, omega=omega))
        with torch.profiler.record_function("rt_sampled_proposal"):
            items = rt_proposal(model, encoded, trie, batch, history, method, teacher_top, novelty_order)
        paths = trie.tokens[items]
        with torch.profiler.record_function("rt_sampled_policy"):
            logits = model.base.candidate_token_logits(encoded, candidate_token_ids=paths)
            per_token, _, _ = trie.transitions(logits, items, history)
            log_policy = per_token.sum(-1)
    with torch.no_grad(), torch.profiler.record_function("rt_sampled_reward"):
        log_ref = reference_logp(ref, batch, paths)
        log_s8, log_v8 = log_components(teacher_scores(inputs.teacher, batch, items), inputs.novelty[items])
        log_u = log_ref + w * log_s8 + (1 - w) * log_v8
    loss = rt_objective(log_policy, log_u, method)
    with torch.no_grad():
        ordered = items.sort(1).values
        repeated = (ordered[:, 1:] == ordered[:, :-1]).sum(1).float() / 8
        values = torch.stack([log_u.mean(), log_ref.mean(), log_policy.mean(),
                              (log_policy - log_u).var(1, unbiased=True).mean(), repeated.mean()])
        metrics = dict(zip(("mean_log_u", "mean_log_pi_sft", "mean_valid_log_pi",
                            "mean_residual_variance", "duplicate_fraction"), values.tolist()))
        metrics["sampled_items_scored"] = items.numel()
    return loss, metrics
