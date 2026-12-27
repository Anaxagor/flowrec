"""Full-epoch Amazon RT-MOGFN training, model selection, and weight interpolation."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import OMEGAS, hypervolume
from scripts.beauty_conditional.rt22_losses import log_mixture, sparse_sasrec_log_policy
from scripts.beauty_conditional.rt_balanced import sample_preferences
from scripts.beauty_conditional.train import EligibleTrie, unique_history

METHODS = ("M1_vargrad_self", "M2_vargrad_sastilt", "M3a_grpo", "M3b_soft_grpo", "M4_snis_ce")
FIXED = {"F_w0": 0.0, "F_w05": 0.5, "F_w1": 1.0}
BATCH, MIN_EPOCHS, MAX_EPOCHS, PATIENCE = 1024, 8, 30, 4
IMPROVEMENT, TIE = 5e-5, 1e-4
BASE_LR = {"tiger": 5e-5, "gpt2": 3e-5}
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "artifacts/mor_amazon_full_20261205"


def epoch_keys(seed, epoch):
    """Independent keys for order, trajectory draws and preference draws."""
    if not 0 <= seed < 1000000 or not 1 <= epoch < 1000:
        raise ValueError("Invalid run seed or epoch")
    key = 2 * (1000 * seed + epoch)
    return key, key + 1, 2000000000 + key


def epoch_rows(n, seed, epoch):
    """Shuffle the entire indexed train split, retaining the final partial batch."""
    if n < 1 or epoch < 1:
        raise ValueError("Expected a nonempty split and a one-based epoch")
    generator = torch.Generator().manual_seed(epoch_keys(seed, epoch)[0])
    return torch.randperm(n, generator=generator).split(BATCH)


def stratified_group(trie, history, draws, first, second, gold, *, allow_blocked_gold=False):
    """Return all eight slots and non-policy slot masses at each sampled ID."""
    fixed = torch.stack((first.reshape(-1), second.reshape(-1)), dim=1)
    gold = gold.reshape(-1, 1)
    if draws.shape != (len(history), 4) or fixed.shape != (len(history), 2) or gold.shape != (len(history), 1):
        raise ValueError("Expected four policy samples and three train-row atoms")
    if ((fixed <= 0) | (fixed > trie.n)).any() or (fixed[:, :, None] == history[:, None]).any():
        raise ValueError("Ineligible prepared training anchor")
    if ((gold <= 0) | (gold > trie.n)).any():
        raise ValueError("Invalid training target")
    blocked = (gold == history).any(1, keepdim=True)
    if blocked.any():
        if not allow_blocked_gold:
            raise ValueError("Ineligible gold target outside Instruments")
        gold = torch.where(blocked, trie.uniform_sample(history, 1), gold)
    items = torch.cat((draws, fixed, gold, trie.uniform_sample(history, 1)), dim=1)
    n_eligible = trie.n - history.ne(0).sum(1)
    # Blocked Instruments targets replace the Dirac slot by a second uniform component.
    atoms = (items[:, :, None] == fixed[:, None]).sum(-1) + ((items == gold) & ~blocked)
    uniform_slots = 1 + blocked.long()
    mass = atoms + uniform_slots / n_eligible.double()[:, None]
    return items, mass

def objective(lp, log_u, omega, method, other_mass=None):
    """Eight candidates per group; log_u and all proposal/advantage weights are stop-grad."""
    log_u = log_u.detach()
    raw = (lp - log_u).var(-1, unbiased=True)
    weights = None
    if method in ("M1_vargrad_self", "M2_vargrad_sastilt"):
        loss = (raw / (1 + 9 * (1 - omega).square())).mean()
    elif method in ("M3a_grpo", "M3b_soft_grpo"):
        reward = log_u if method == "M3a_grpo" else log_u - lp.detach()
        advantage = (reward - reward.mean(1, keepdim=True)) / reward.std(
            1, keepdim=True, unbiased=False).clamp_min(1e-8)
        loss = -(advantage.detach() * lp).mean()
    elif method == "M4_snis_ce":
        weights = (log_u - log_mixture(lp, 4, other_mass)).softmax(1).detach()
        loss = -(weights * lp).sum(1).mean()
    else:
        raise ValueError(f"Unknown training method {method}")
    return loss, raw.detach(), weights


def step_loss(model, ref, inputs, trie, batch, omega, method, anchors, *, log_stats=True, allow_blocked_gold=False):
    from .models import condition, encode, policy_sample, valid_logp

    if model.training or ref.training:
        raise ValueError("Student and reference require dropout-disabled eval mode")
    if method in FIXED:
        method = METHODS[0]
    history = unique_history(batch)
    if omega.shape != (len(history),) or not ((omega >= 0) & (omega <= 1)).all():
        raise ValueError("Expected one preference in [0,1] per example")
    on_policy = method in ("M3a_grpo", "M3b_soft_grpo")
    other_mass = None
    with condition(model, omega):
        state = encode(model, batch)
        with torch.no_grad():
            draws = policy_sample(model, state, trie, history, 8 if on_policy else 4)
            if on_policy:
                items = draws
            else:
                first, second = (("joint_top", "teacher_top") if method == "M2_vargrad_sastilt"
                                 else ("sft_joint_top", "sft_top"))
                items, other_mass = stratified_group(
                    trie, history, draws, anchors[first], anchors[second], batch["target_item_ids"],
                    allow_blocked_gold=allow_blocked_gold)
        # Score the frozen reward before retaining candidate K/V tensors for student backward.
        with torch.no_grad(), condition(ref, omega):
            ref_lp = valid_logp(ref, encode(ref, batch), trie, history, items)
            log_v = inputs.novelty[items].double().clamp_min(.05).log()
            w = omega[:, None]
            log_u = ref_lp + 8 * (1 - w) * log_v
            if method == "M2_vargrad_sastilt":
                if inputs.teacher.training:
                    raise ValueError("SASRec requires eval mode")
                log_u += .5 * w * sparse_sasrec_log_policy(inputs.teacher, batch, items, anchors["sasrec_log_z"])
        lp = valid_logp(model, state, trie, history, items)
    loss, raw, weights = objective(lp, log_u, omega, method, other_mass)
    if not log_stats:
        return loss, {}
    masks = {"raw_var_w1": omega == 1, "raw_var_mid": (omega > 0) & (omega < 1), "raw_var_w0": omega == 0}
    stats = {key: raw[mask].mean().item() if mask.any() else None for key, mask in masks.items()}
    stats["ess"] = weights.square().sum(1).reciprocal().mean().item() if weights is not None else None
    return loss, stats


def select_epoch(history):
    peak = max(row["beam_hv"] for row in history)
    eligible = (row for row in history if row["beam_hv"] >= peak - TIE)
    return max(eligible, key=lambda row: (row["beam_tail_ndcg"], row["beam_hv"], -row["epoch"]))


def stopping(history):
    peak, stale = -math.inf, 0
    for row in history:
        if row["beam_hv"] > peak + IMPROVEMENT:
            peak, stale = row["beam_hv"], 0
        else:
            stale += 1
    return len(history) >= MAX_EPOCHS or (len(history) >= MIN_EPOCHS and stale >= PATIENCE)


def interpolate(left, right, omega, parameter_names):
    if left.keys() != right.keys() or not 0 <= omega <= 1:
        raise ValueError("Incompatible endpoint checkpoints or interpolation weight")
    result = {}
    for key, a in left.items():
        b = right[key]
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError(f"Soup endpoint mismatch in {key}")
        if key in parameter_names and a.is_floating_point():
            result[key] = a if omega == 0 else b if omega == 1 else torch.lerp(a, b, omega)
        elif torch.equal(a, b):
            result[key] = a
        else:
            raise ValueError(f"Soup endpoint buffers differ in {key}")
    return result


def _json(path, values):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _save(path, values):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(values, tmp)
    tmp.replace(path)


@contextmanager
def _lock(dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _optimizer(model, backbone):
    cond = list(model.conditioning_parameters()) if hasattr(model, "conditioning_parameters") else []
    ids = {id(p) for p in cond}
    base = [p for p in model.parameters() if id(p) not in ids]
    if not all(p.requires_grad for p in model.parameters()):
        raise ValueError("All student parameters must be trainable")
    groups = [dict(params=base, lr=BASE_LR[backbone])]
    if cond:
        groups.append(dict(params=cond, lr=3e-4))
    return torch.optim.AdamW(groups, weight_decay=.01), cond


@torch.no_grad()
def _modulation_norm(model):
    if not hasattr(model, "conditioner"):
        return 0.
    head = model.model.lm_head
    weight = model.conditioner[0].weight
    state = model.conditioner(weight.new_tensor([[0., 1.]]))
    _, gamma, beta, raw_gate = state.split(
        [model.bias_size, head.down.in_features, head.down.in_features, head.down.out_features], -1)
    matrix = (head.up.weight * (1 + raw_gate.tanh())) @ head.down.weight
    return torch.cat((gamma.flatten(), beta.flatten(), matrix.flatten())).norm().item()


def _checkpoint_rng(device, generator):
    return dict(cpu=torch.get_rng_state(), omega=generator.get_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore_rng(saved, device, generator):
    torch.set_rng_state(saved["cpu"])
    generator.set_state(saved["omega"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda"], device)


def _validate_rows(rows, loader, omegas, decoders):
    expected = {(float(w), d) for w in omegas for d in decoders}
    if (len(rows) != len(expected) or {(r["omega"], r["decoder"]) for r in rows} != expected
            or any(r["users"] != len(loader.dataset) for r in rows)):
        raise ValueError("Incomplete preference/decoder grid or LOO evaluation split")
    return rows


def _eval(inputs, model, directory, split, checkpoint, method, dataset, backbone, omegas, decoders):
    from .evaluation import evaluate_grid

    loader = inputs.dm.val_dataloader() if split == "validation" else inputs.dm.test_dataloader()
    rows = evaluate_grid(inputs, model, loader, dataset=dataset, backbone=backbone, run=method,
                         split=split, checkpoint=checkpoint, output_dir=directory, omegas=omegas,
                         decoders=decoders, normalized=True, seed=42)
    return _validate_rows(rows, loader, omegas, decoders)


@torch.inference_mode()
def _epoch_grid(inputs, model, trie, omegas):
    """Metrics-only convergence monitor. Selected runs get full per-user and item exports."""
    from .models import condition, decode

    device = next(model.parameters()).device
    loader = inputs.dm.val_dataloader()
    discount = torch.arange(2, 12, device=device, dtype=torch.double).log2().reciprocal()
    tail = inputs.tail.to(device)
    novelty = inputs.novelty.to(device, torch.double)
    totals = torch.zeros((len(omegas), 3), dtype=torch.double, device=device)
    users = 0
    tail_users = torch.zeros((), dtype=torch.long, device=device)
    for raw in loader:
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in raw.items()}
        gold = batch["target_item_ids"].flatten()
        users += len(gold)
        is_tail = tail[gold]
        tail_users += is_tail.sum()
        for index, value in enumerate(omegas):
            w = torch.full((len(gold),), value, device=device)
            with condition(model, w):
                ids, _ = decode(model, batch, trie, decoder="beam", k=10, normalized=True)
            ndcg = ((ids == gold[:, None]) * discount).sum(1)
            totals[index] += torch.stack((ndcg.sum(), novelty[ids].mean(1).sum(), (ndcg * is_tail).sum()))
    tail_count = tail_users.item()
    if users != len(loader.dataset) or not tail_count:
        raise ValueError("Incomplete validation split or empty tail cohort")
    return [dict(decoder="beam", omega=w, users=users, tail_users=tail_count, ndcg=sums[0]/users,
                 novelty=sums[1]/users, tail_ndcg=sums[2]/tail_count) for w, sums in zip(omegas, totals.tolist())]


def _snapshot(path, context, model, opt, progress, rng, device):
    _save(path, dict(config=context, model=model.state_dict(), optimizer=opt.state_dict(),
                     progress=progress, rng=_checkpoint_rng(device, rng)))


def _publish_steps(path, records):
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records))
    tmp.replace(path)


def _publish_best(dest, candidates, history):
    best = select_epoch(history)
    chosen = candidates / f"epoch-{best['epoch']}.pt"
    output = dest / "best.pt"
    if not output.exists() or not chosen.samefile(output):
        pending = dest / "best.pt.tmp"
        pending.unlink(missing_ok=True)
        os.link(chosen, pending)
        pending.replace(output)
    _json(dest / "selection.json", best)
    return best


def _train(inputs, dataset, backbone, method, seed, device, dest, context, anchors):
    from .models import make_student

    ref = inputs.model.to(device).eval().requires_grad_(False)
    inputs.novelty = inputs.novelty.to(device)
    if method == "M2_vargrad_sastilt":
        inputs.teacher.to(device).eval().requires_grad_(False)
    torch.manual_seed(seed)
    fixed = FIXED.get(method)
    model = make_student(ref, conditioned=fixed is None).to(device).eval()
    opt, cond = _optimizer(model, backbone)
    trie = EligibleTrie(inputs.tokens, device)
    train_data, collate = create_indexed_parts(inputs.dm, None)
    omegas = OMEGAS if fixed is None else (fixed,)
    rng = torch.Generator(device=device)
    last = dest / "last.pt"
    progress = dict(epoch=1, batch=0, step=0, history=[], records=[], training_seconds=0., validation_seconds=0.)
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["config"] != context:
            raise ValueError("Resume checkpoint configuration or inputs changed")
        model.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        progress = saved["progress"]
        _restore_rng(saved["rng"], device, rng)
        del saved
        _publish_steps(dest / "steps.jsonl", progress["records"])

    candidates = dest / ".candidates"
    candidates.mkdir(exist_ok=True)
    while not stopping(progress["history"]):
        epoch = progress["epoch"]
        if progress["batch"] == 0:  # Keep restored RNG states for mid-epoch resumes.
            _, sampling, preference = epoch_keys(seed, epoch)
            torch.manual_seed(sampling)
            rng.manual_seed(preference)
        batches = epoch_rows(len(train_data), seed, epoch)
        for pos in range(progress["batch"], len(batches)):
            started = time.monotonic()
            rows = batches[pos]
            batch = collate(rows.tolist())
            if not torch.equal(batch["example_indices"], rows):
                raise ValueError("Anchor lookup and training batch row order differ")
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            omega = (sample_preferences(len(rows), device, rng) if fixed is None else
                     torch.full((len(rows),), fixed, device=device))
            step = progress["step"] + 1
            log = step == 1 or step % 50 == 0 or pos + 1 == len(batches)
            opt.zero_grad(set_to_none=True)
            loss, stats = step_loss(model, ref, inputs, trie, batch, omega, method,
                                    {k: v[rows].to(device) for k, v in anchors.items()}, log_stats=log,
                                    allow_blocked_gold=dataset == "instruments")
            loss.backward()
            if log:
                cond_norm = math.sqrt(sum(p.grad.detach().float().square().sum().item()
                                          for p in cond if p.grad is not None))
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            progress["training_seconds"] += time.monotonic() - started
            progress.update(step=step, batch=pos + 1)
            if log:
                record = dict(epoch=epoch, step=step, batch=pos + 1, examples=len(rows),
                              loss=loss.item(), grad_norm=norm.item(), cond_grad_norm=cond_norm,
                              lm_head_mod_l2_at_w0=_modulation_norm(model), **stats)
                progress["records"].append(record)
                _snapshot(last, context, model, opt, progress, rng, device)
                _publish_steps(dest / "steps.jsonl", progress["records"])
                print(json.dumps(record, allow_nan=False), flush=True)

        # Epoch-end train state is durable before decoding. An interrupted validation can replay.
        candidate = candidates / f"epoch-{epoch}.pt"
        if not candidate.exists():
            _save(candidate, dict(model=model.state_dict(), epoch=epoch, step=progress["step"], config=context))
        digest = sha256_file(candidate)
        start_eval = time.monotonic()
        # Dataloader iterator creation consumes global RNG, even for deterministic beam search.
        # Validation and any interrupted validation replay must not affect later proposal draws.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            grid = _epoch_grid(inputs, model, trie, omegas)
        hv = hypervolume([(r["ndcg"], r["novelty"]) for r in grid])
        tails = [r["tail_ndcg"] for r in grid]
        if any(t is None or not math.isfinite(t) for t in tails):
            raise ValueError("Missing validation tail targets")
        record = dict(epoch=epoch, step=progress["step"], beam_hv=hv,
                      beam_tail_ndcg=sum(tails) / len(tails), checkpoint_sha256=digest)
        _json(dest / f"validation-{epoch}.json", dict(**record, points=grid))
        progress["history"].append(record)
        progress["validation_seconds"] += time.monotonic() - start_eval
        progress.update(epoch=epoch + 1, batch=0)
        _snapshot(last, context, model, opt, progress, rng, device)
        # Keep candidate weights while they can still win the 1e-4 tie-break.
        maximum = max(r["beam_hv"] for r in progress["history"])
        for r in progress["history"]:
            if r["beam_hv"] < maximum - TIE:
                (candidates / f"epoch-{r['epoch']}.pt").unlink(missing_ok=True)
        _publish_best(dest, candidates, progress["history"])

    best = _publish_best(dest, candidates, progress["history"])
    output = dest / "best.pt"
    if sha256_file(output) != best["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint differs from validation")
    model.load_state_dict(torch.load(output, map_location="cpu", weights_only=True)["model"], strict=True)
    final_omegas = omegas
    if method == "M1_vargrad_self" and (dataset, backbone) == ("beauty", "tiger"):
        # Direct M1-vs-F_w05 comparison has its own point outside the six-point primary grid.
        final_omegas = sorted((*omegas, .5))
    for split in ("validation", "test"):
        _eval(inputs, model, dest / "selected", split, best["checkpoint_sha256"],
              method, dataset, backbone, final_omegas, ("beam", "sample"))
    result = dict(**best, dataset=dataset, backbone=backbone, method=method, seed=seed,
                  best_epoch=best["epoch"], epochs=len(progress["history"]), steps=progress["step"],
                  training_seconds=progress["training_seconds"], validation_seconds=progress["validation_seconds"])
    _json(dest / "complete.json", result)
    return result


def _soup(inputs, cell, dest, dataset, backbone, seed, context, device):
    from .models import make_student

    ends = []
    hashes = []
    for name in ("F_w0", "F_w1"):
        run = cell / "runs" / name / f"seed-{seed}"
        receipt = json.loads((run / "complete.json").read_text())
        path = run / "best.pt"
        digest = sha256_file(path)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        expected = dict(input_manifest_sha256=inputs.manifest_sha256, dataset=dataset, backbone=backbone,
                        seed=seed, method=name)
        if (digest != receipt["checkpoint_sha256"] or any(saved["config"].get(k) != v for k, v in expected.items())):
            raise ValueError(f"Incompatible selected {name} endpoint")
        ends.append(saved["model"])
        hashes.append(digest)
    model = make_student(inputs.model, conditioned=False).to(device).eval()
    parameter_names = {k for k, _ in model.named_parameters(remove_duplicate=False)}
    for w in OMEGAS:
        model.load_state_dict(interpolate(*ends, w, parameter_names), strict=True)
        digest = hashlib.sha256(json.dumps([*hashes, w]).encode()).hexdigest()
        for split in ("validation", "test"):
            _eval(inputs, model, dest / "selected", split, digest, "soup",
                  dataset, backbone, (w,), ("beam", "sample"))
    result = dict(context, endpoint_sha256=hashes, steps=0, omegas=OMEGAS)
    _json(dest / "complete.json", result)
    return result


def run(root, dataset, backbone, method, seed, device):
    from .gate import authorize
    from .inputs import load_inputs
    from .shortlists import load_or_prepare

    root, device = Path(root), torch.device(device)
    if method not in (*METHODS, *FIXED, "soup") or seed not in (42, 43, 44):
        raise ValueError("Unknown method or benchmark seed")
    if (method in FIXED or method == "soup") and (dataset, backbone) != ("beauty", "tiger"):
        raise ValueError("Fixed-preference and soup controls require Beauty × TIGER")
    authorize(root, dataset, backbone, method, seed)
    cell = root / dataset / backbone
    dest = cell / "runs" / method / f"seed-{seed}"
    with _lock(dest):
        inputs = load_inputs(dataset, backbone, root=root)
        anchors, metadata = {}, {}
        if method in (*FIXED, "M1_vargrad_self", "M4_snis_ce", "M2_vargrad_sastilt"):
            kind = "sasrec" if method == "M2_vargrad_sastilt" else "self"
            anchors, metadata = load_or_prepare(inputs, dataset, backbone, cell / "shortlists", kind, device)
        context = dict(schema=1, dataset=dataset, backbone=backbone, method=method, seed=seed,
                       input_manifest_sha256=inputs.manifest_sha256, shortlist_sha256=metadata.get("sha256"),
                       batch_size=BATCH, min_epochs=MIN_EPOCHS, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                       hv_min_delta=IMPROVEMENT, hv_tie=TIE, base_lr=BASE_LR[backbone], conditioning_lr=3e-4,
                       grad_clip=.5, weight_decay=.01, group_size=8, novelty_floor=.05, fixed_omega=FIXED.get(method),
                       eval_seed=42, normalized=True, shuffle="2*(1000*seed+epoch)",
                       sampling_rng="shuffle+1", preference_rng="shuffle+2000000000",
                       dropout=False, gradient_accumulation=1, device_type=device.type)
        config = dest / "config.json"
        if config.exists() and json.loads(config.read_text()) != context:
            raise ValueError("Existing run config differs")
        _json(config, context)
        if (dest / "complete.json").exists():
            result = json.loads((dest / "complete.json").read_text())
            if method != "soup" and sha256_file(dest / "best.pt") != result["checkpoint_sha256"]:
                raise ValueError("Selected checkpoint changed after completion")
            return result
        if method == "soup":
            return _soup(inputs, cell, dest, dataset, backbone, seed, context, device)
        return _train(inputs, dataset, backbone, method, seed, device, dest, context, anchors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", choices=("beauty", "instruments"), required=True)
    parser.add_argument("--backbone", choices=BASE_LR, required=True)
    parser.add_argument("--method", choices=(*METHODS, *FIXED, "soup"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.dataset, args.backbone, args.method, args.seed, args.device),
                     indent=2), flush=True)
