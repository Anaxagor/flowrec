"""Beauty Pilot 2.1: tilt the frozen *eligible-child* TIGER policy using novelty alone."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.rt_losses import _row_hash, rt_objective
from scripts.beauty_conditional.train import eligible_mask, teacher_scores, unique_history

SCHEMA = "beauty-rt21-train-anchors-v1"


@torch.no_grad()
def dense_anchors(scores, novelty, history):
    """IDs start at one. PyTorch argmax breaks exact ties by the lowest internal ID."""
    allowed = eligible_mask(history, novelty.numel())
    if not allowed.any(1).all():
        raise ValueError("No eligible items")
    sas = scores.masked_fill(~allowed, -torch.inf).argmax(1) + 1
    s = scores.double().sigmoid().clamp_min_(1e-6)
    joint = (s * novelty).masked_fill_(~allowed, -torch.inf).argmax(1) + 1
    return sas, joint


def load_rt21_shortlist(inputs, directory):
    root = Path(directory)
    path = root / "shortlist.pt"
    meta = json.loads((root / "shortlist.json").read_text())
    n, catalog = len(inputs.dm.train_dataset), len(inputs.tokens)
    row_hash = _row_hash(torch.arange(n))
    if (meta["sha256"] != sha256_file(path) or meta["schema"] != SCHEMA or meta["split"] != "train"
        or meta["input_manifest_sha256"] != inputs.manifest_sha256
        or meta["train_rows_sha256"] != row_hash or meta["prepared_rows"] != n or meta["catalog_size"] != catalog):
        raise ValueError("Pilot 2.1 shortlist checksum, protocol, input manifest or train order mismatch")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if any(saved[k] != meta[k] for k in ("schema","split","train_rows_sha256","input_manifest_sha256")):
        raise ValueError("Shortlist payload metadata differs")
    top, joint = saved["teacher_top"], saved["joint_top"]
    if any(x.dtype != torch.long or x.shape != (n,) or not ((x >= 1) & (x <= catalog)).all() for x in (top,joint)):
        raise ValueError("Shortlist must cover all train rows with valid item IDs")
    return top, joint, meta


@torch.no_grad()
def prepare_rt21_shortlist(inputs, directory, *, batch_size=128):
    """Separate offline CPU preparation. Both anchors are eligibility-filtered on each train history."""
    root = Path(directory)
    root.mkdir(exist_ok=True, parents=True)
    path, manifest = root / "shortlist.pt", root / "shortlist.json"
    if manifest.exists():
        return load_rt21_shortlist(inputs, directory)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    if batch_size < 1:
        raise ValueError("Positive batch_size required")
    start = time.monotonic()
    teacher = inputs.teacher.cpu().eval()
    v = inputs.novelty[1:].detach().cpu().double()
    rows = torch.arange(len(dataset))
    teacher_top, joint_top = torch.empty_like(rows), torch.empty_like(rows)
    for idx in rows.split(batch_size):
        batch = collate(idx.tolist())
        scores = teacher_scores(teacher, batch)
        teacher_top[idx], joint_top[idx] = dense_anchors(scores, v, unique_history(batch))
    elapsed = time.monotonic() - start
    common = dict(schema=SCHEMA, split="train", train_rows_sha256=_row_hash(rows),
                  input_manifest_sha256=inputs.manifest_sha256)
    tmp = root / ("shortlist-" + uuid.uuid4().hex + ".tmp")
    torch.save(dict(**common, teacher_top=teacher_top, joint_top=joint_top), tmp)
    tmp.replace(path)
    meta = dict(**common, sha256=sha256_file(path), path=str(path.resolve()), prepared_rows=len(dataset),
                catalog_size=len(v), batch_size=batch_size, device="cpu", dense_preparation_seconds=elapsed,
                score_values_computed=len(dataset)*len(v), teacher_top="argmax eligible raw SASRec score",
                joint_top="argmax eligible max(sigmoid(SASRec logit),1e-6)*V, float64",
                tie_break="lowest internal item ID", eligibility="exclude distinct observed history IDs")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    tmp.replace(manifest)
    return load_rt21_shortlist(inputs, root)


@torch.no_grad()
def rt21_proposal(model, encoded, trie, batch, history, method, teacher_top=None, joint_top=None):
    if method == "rt_grpo":
        return trie.policy_sample(model.base, encoded, history, 8)
    if method != "rt_vargrad" or teacher_top is None or joint_top is None:
        raise ValueError("RT 2.1 VarGrad requires precomputed S*V and SASRec anchors")
    gold = batch["target_item_ids"].reshape(-1)
    sas = teacher_top.to(gold.device).reshape(-1)
    joint = joint_top.to(gold.device).reshape(-1)
    if sas.shape != gold.shape or joint.shape != gold.shape:
        raise ValueError("Provide one prepared joint and teacher ID per train example")
    anchors = torch.stack([joint, sas, gold], 1)
    if (anchors <= 0).any() or (anchors > trie.n).any() or (anchors[:, :, None] == history[:, None, :]).any():
        raise ValueError("Ineligible mixed-proposal anchor")
    draws = trie.policy_sample(model.base, encoded, history, 4)
    return torch.cat([draws, anchors, trie.uniform_sample(history, 1)], 1)


def valid_logp(base, encoded, trie, history, items):
    logits = base.candidate_token_logits(encoded, candidate_token_ids=trie.tokens[items])
    token_lp, _, _ = trie.transitions(logits, items, history, strict=torch.is_grad_enabled())
    return token_lp.sum(-1)


def rt21_loss(model, ref, inputs, trie, batch, omega, method, teacher_top=None, joint_top=None):
    if model.training or ref.training:
        raise ValueError("Disable dropout for both policies")
    history = unique_history(batch)
    w = omega.reshape(-1, 1)
    if w.size(0) != len(history) or not torch.all((w >= 0) & (w <= 1)):
        raise ValueError("Supply one omega in [0,1] per example")
    with model.decoder_condition(omega):
        encoded = model.encoded_batch(dict(batch, omega=omega))
        with torch.profiler.record_function("rt_sampled_proposal"):
            items = rt21_proposal(model, encoded, trie, batch, history, method, teacher_top, joint_top)
        with torch.profiler.record_function("rt_sampled_policy"):
            log_policy = valid_logp(model.base, encoded, trie, history, items)
    with torch.no_grad(), torch.profiler.record_function("rt_sampled_reward"):
        log_ref = valid_logp(ref, ref.cache_history_encoding(batch), trie, history, items)
        log_v = inputs.novelty[items].double().clamp_min(1e-6).log()
        log_u = log_ref + 8 * (1 - w) * log_v
    loss = rt_objective(log_policy, log_u, method)
    with torch.no_grad():
        ordered = items.sort(1).values
        repeated = (ordered[:, 1:] == ordered[:, :-1]).sum(1).float() / 8
        residual = log_policy-log_u
        values = torch.stack([log_u.mean(), log_ref.mean(), log_policy.mean(), residual.var(1, unbiased=True).mean(),
                              repeated.mean(), residual.abs().max()])
        metrics = dict(zip(("mean_log_u","mean_log_pi_sft","mean_valid_log_pi","mean_residual_variance",
                            "duplicate_fraction","max_abs_residual"), values.tolist()))
        metrics["sampled_items_scored"] = items.numel()
    return loss, metrics
