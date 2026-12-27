"""Beauty 2014 training with fixed or conditional rewards and matched validation."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scripts.beauty_conditional import section5
from flowrec.ft_methods.mogfn.calibration import calibrate
from flowrec.ft_methods.mogfn.cache import RewardCache, identity as cache_identity
from flowrec.ft_methods.mogfn.checkpoints import save_best, capture_progress, resume_progress
from flowrec.ft_methods.mogfn.method import select_epoch, should_stop, paired_backward
from torch.utils.data import DataLoader

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional import curriculum, hierarchical_reward, paired_audit, pareto_cache, sequential_front
from scripts.beauty_conditional.reward_pairs import BeautyRewards, PAIRS
from scripts.beauty_conditional.pareto_pilot import evaluate
from scripts.beauty_conditional.rt_model import ENCODINGS, INJECTIONS, RTConditionalTiger, evaluate_grid
from scripts.beauty_conditional.train import (
    ConditionalTiger, EligibleTrie, _indices, _move, _norm, _write,
    dense_target, eligible_mask, log_components, selection, teacher_scores, unique_history,
)
from scripts.mor_amazon.inputs import load_inputs
from scripts.mor_amazon.train import BASE_LR, _lock, _save

BATCH, MIN_EPOCHS, MAX_EPOCHS, PATIENCE = 2048, 10, 500, 5


def curriculum_target(scores, novelty, history, omega, reward, tau, *, trie=None):
    if reward == "hierarchical":
        rel, nov = log_components(scores, novelty[None], tau=tau)
        return hierarchical_reward.hierarchical_target(trie, history, omega, rel, nov)
    if reward == "exp":
        w = omega.reshape(-1, 1).double()
        # The temperature applies only to SASRec logits. Keep V and eligibility fixed.
        logq = w * (scores.double() / paired_audit.EXP_T) + (1 - w) * (
            tau * novelty.double().clamp_min(1e-6).log()
        )
        return logq.masked_fill(~eligible_mask(history, novelty.numel()), -torch.inf).softmax(1)
    if reward == "linear":
        from scripts.beauty_conditional.linear_reward import linear_target
        if tau != 8:
            raise ValueError("Linear requires tau=8")
        return linear_target(scores, novelty, history, omega)
    return dense_target(scores, novelty, history, omega, reward, tau=tau)


CELLS = [("F1", "db"), ("F1", "prefix_ce")]
LINEAR_CELLS = [("linear", method) for _, method in CELLS]
HIERARCHICAL_CELLS = [("hierarchical", method) for _, method in CELLS]
RANK_CELLS = [(label, method) for method in ("prefix_ce", "db") for label in pareto_cache.LABELS]
SEEDS = (42, 43, 44)
COMBINATIONS = ("random_head+detach", "random_head+mlp_lr10", "random_head+detach+mlp_lr10")
ABLATIONS = ("detach", "mlp_lr10", "lambda2", "no_sft", "random_head", *COMBINATIONS)
GRID = (0., .25, .5, .75, 1.)
MONITOR = "val/grid_hv"
SELECTION_RULE = "max_grid_hv_then_tail_then_earliest"


def epoch_seeds(seed, epoch):
    """Separate shuffle and sampling streams, paired across methods and powers."""
    if not 1 <= epoch <= MAX_EPOCHS or not 0 <= seed < 1000000:
        raise ValueError("Invalid run seed or epoch")
    key = 2 * (1000 * seed + epoch)
    return key, key + 1


def epoch_rows(n, seed, epoch):
    generator = torch.Generator().manual_seed(epoch_seeds(seed, epoch)[0])
    return torch.randperm(n, generator=generator).split(BATCH)


CONSTRAINED_RULE = "max_feasible_hv_then_tail_then_earliest"


def classic_cells(loss):
    if loss is None:
        return CELLS
    if loss == "sft":
        return [(None, loss)]
    if loss != "subtb" and loss not in sequential_front.STUDIES:
        raise ValueError(f"Unknown loss {loss}")
    return [("F1", loss)]


def stopping(history, initial_hv, metric="beam_hv", max_epochs=MAX_EPOCHS, *, floor=None):
    if floor is not None or not history or "accuracy_ratio" in history[0]:
        return should_stop(history, metric=metric, floor=floor, min_epochs=MIN_EPOCHS,
                           max_epochs=max_epochs, patience=PATIENCE)
    # Legacy .args compared against epoch zero. Keep that behavior for their histories only.
    peak, stale = initial_hv, 0
    for row in history:
        if row[metric] > peak:
            peak, stale = row[metric], 0
        elif row["epoch"] > MIN_EPOCHS:
            stale += 1
    return len(history) >= max_epochs or stale >= PATIENCE


def floor_for_weight(floor, fixed):
    return floor if fixed is None or fixed == 1 else None


def relative_accuracy(validation, baseline):
    # Fixed has one point. The conditional grid is ordered and ends at ω=1.
    points = validation.get("points", [validation])
    if len(points) > 1 and [r["omega"] for r in points] != list(GRID):
        raise ValueError("Unexpected validation grid")
    if baseline <= 0:
        raise ValueError("The reference SFT NDCG@10 must be positive")
    return [point["ndcg"] / baseline for point in points]


@torch.inference_mode()
def control_probe(model, inputs, trie, loader, device, tau, *, band=None, reward="F1", factors=None):
    """Compare correct vs swapped omega on the same prefixes for each target."""
    novelty = inputs.novelty[1:].to(device)
    pairs = ((0., 1.), (.2, .8))
    totals = {w: [] for pair in pairs for w in pair}
    generator = torch.Generator(device=device).manual_seed(1742)
    start = 0
    for data in loader:
        batch = _move(data, device)
        hist = unique_history(batch)
        if band is not None:
            # A purchase can be off support. Use identical sampled prefixes for both predictions.
            idx = torch.arange(start, start + len(hist), device=device)
            start += len(hist)
            for w in totals:
                batch["omega"] = torch.full((len(hist),), w, device=device)
                q = sequential_front.target(inputs, batch, hist, band, idx, reward, tau)
                items = sequential_front.draw(q, generator)
                ce = []
                for value in (w, 1-w):
                    logits = model.candidate_token_logits(dict(batch, omega=value), candidate_token_ids=trie.tokens[items])
                    ce.append(trie.transitions(logits, items, hist, q)[2].mean(1))
                totals[w].append(torch.stack(ce, dim=1))
            continue
        items = batch["target_item_ids"].reshape(-1, 1)
        scores = teacher_scores(inputs.teacher, batch)
        for pair in pairs:
            logits = {w: model.candidate_token_logits(dict(batch, omega=w), candidate_token_ids=trie.tokens[items])
                      for w in pair}
            for w, other in (pair, pair[::-1]):
                omega = scores.new_full((len(items),), w)
                q = (factors.target(reward, batch, scores, hist, omega) if factors is not None
                     else curriculum_target(scores, novelty, hist, omega, reward, tau, trie=trie))
                ce = [trie.transitions(logits[v], items, hist, q)[2][:, 0] for v in (w, other)]
                totals[w].append(torch.stack(ce, dim=1))
    # A pooled gain can hide a regression at one endpoint. Depth zero is the
    # full root distribution. Later depths condition on the probe's prefix sample.
    rows = []
    for pair in pairs:
        for w, other in (pair, pair[::-1]):
            correct, swapped = torch.cat(totals[w]).mean(0)
            rows.append(dict(omega=w, swapped_omega=other, correct_ce=correct.mean().item(),
                             swapped_ce=swapped.mean().item(), gap=(swapped-correct).mean().item(),
                             gap_by_depth=(swapped-correct).tolist()))
    return rows


def train_cell(inputs, trie, collate, n, validate, path, seed, method, args, val,
               *, reward="F1", bands=None, factors=None, ranks=None, reward_cache=None):
    device, smoke, tau = args.device, args.smoke, args.tau
    torch.manual_seed(seed)
    architecture = dict(injection=args.injection, encoding=args.encoding)
    fixed = getattr(args, "fixed_omega", None)
    conditional = fixed is None and ranks is None and method != "sft"
    if conditional:
        model = RTConditionalTiger(inputs.model, **architecture)
    else:
        architecture = dict(fixed_omega=fixed) if fixed is not None else {}
        model = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False).requires_grad_(True)
    model.to(device).eval()
    model.base.pack_sid_candidates = bool(args.loss and not args.unpacked_candidates)
    novelty = inputs.novelty[1:].to(device)
    params = list(model.parameters())
    if not all(p.requires_grad for p in params):
        raise RuntimeError("The complete TIGER backbone must be trainable")
    ablation = getattr(args, "ablation", None)
    flags = (ablation or "").split("+")
    if "random_head" in flags:
        # Match nn.Linear's default weight scale, keeping the zero bias.
        layer = model.conditioner[-1]
        bound = layer.in_features ** -0.5
        torch.nn.init.uniform_(layer.weight, -bound, bound)
    rho = 2. if ablation == "lambda2" else 1.
    study5 = getattr(args, "section5", False)
    if study5:
        rho = args.rho
        if args.detach_conditioner:
            flags.append("detach")
        policy_rng = torch.Generator(device=device).manual_seed(1000001742)
    else:
        policy_rng = None
    groups = params
    if "mlp_lr10" in flags:
        groups = [dict(params=model.base.parameters()),
                  dict(params=model.conditioner.parameters(), lr=10 * BASE_LR["tiger"])]
    opt = torch.optim.AdamW(groups, lr=BASE_LR["tiger"], weight_decay=.01)

    def loss_pair(idx, update, check=False):
        data = collate(idx.tolist())
        if not torch.equal(data["example_indices"], idx):
            raise RuntimeError("Requested and collated example indices differ")
        batch = _move(data, device)
        if method == "sft":
            ids = batch["target_token_ids"]
            logits = model.candidate_token_logits(batch, candidate_token_ids=ids[:, None])
            sft = curriculum.weighted_sft(logits[:, 0], ids, batch["target_token_mask"],
                                          logits.new_ones(len(ids)))
            return sft, sft.new_zeros(())
        # The fixed control consumes the same RNG draw as its conditioned pair.
        # The older unconditional rank study had no preference draw.
        if ranks is None:
            omega = torch.rand(len(idx), device=device)
            if study5:
                omega = section5.preference(omega, args.omega_distribution)
            if conditional:
                batch["omega"] = omega
            else:
                omega.fill_(fixed)
        history = unique_history(batch)
        if bands is not None:
            q = sequential_front.target(inputs, batch, history, bands[0], idx.to(device), reward, tau)
            return sequential_front.losses(model, trie, batch, history, q, check, method=method)
        if reward_cache is not None:
            q, scores = reward_cache.lookup(data["example_indices"], history, omega, tau)
        else:
            scores = teacher_scores(inputs.teacher, batch)
            if ranks is not None:
                q = pareto_cache.targets(ranks[idx.numpy(), pareto_cache.LABELS.index(reward)], device)
            elif factors is not None:
                q = factors.target(reward, batch, scores, history, omega)
            else:
                q = curriculum_target(scores, novelty, history, omega, reward, tau, trie=trie)
        # Keep the original RNG stream for omega, including the control draw on Policy/Target.
        # Only Curriculum uses this draw. Its proposal requires untransformed SASRec logits.
        if scores is None:
            scores = (torch.zeros_like(q) if args.path_sampler in ("policy", "target")
                      else teacher_scores(inputs.teacher, batch))
        items = curriculum.sample(scores, history, batch["target_item_ids"], update)
        if study5 and args.path_sampler != "curriculum":
            if args.path_sampler == "policy":
                aux_items = section5.policy_paths(model, trie, batch, history, policy_rng,
                                                  args.auxiliary_draws, args.exploration_epsilon)
            elif args.path_sampler == "target":
                aux_items = torch.multinomial(q, args.auxiliary_draws, replacement=True, generator=policy_rng) + 1
            else:
                aux_items = items[:, 1:]
            return section5.auxiliary_only(model, trie, batch, aux_items, history, q, method, check)
        return curriculum.losses(model, trie, batch, items, history, q, method, check)

    meta = dict(seed=seed, reward=reward, method=method, config=sha256_file(path.parents[1] / "config.json"),
                architecture=architecture, parameters=sum(p.numel() for p in params))
    latest = path / "last.pt"
    compact = bool(args.loss and not args.archive_epochs)
    partial = path / "partial.pt"
    pending = path / "pending.pt"
    history = []
    step = 0
    lam = 0.
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise RuntimeError("Incompatible checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, step, lam = state["history"], state["step"], state["lambda_aux"]
        if state["epoch"] != len(history) or not history or history[-1]["step"] != step:
            raise RuntimeError("Checkpoint does not match the recorded training history")
        if method != "sft" and lam != json.loads((path/"calibration.json").read_text())["lambda_aux"]:
            raise RuntimeError("Checkpoint calibration mismatch")
        # A crash can leave history.json one epoch behind, even at early stop.
        _write(path / "history.json", history)
        del state
    elif method == "sft":
        lam = 0.
    elif (path / "epoch-1.pt").is_file() or partial.is_file() or pending.is_file():
        lam = json.loads((path / "calibration.json").read_text())["lambda_aux"]
    else:
        torch.manual_seed(1742)
        norms = []
        calibration = _indices(n, 32 if smoke else BATCH, 1 if smoke else 5, 1742)
        for idx in calibration:
            sft, aux = loss_pair(idx, 0, check=True)
            norms.append(dict(sft=_norm(sft, params, True), aux=_norm(aux, params)))
        lam = calibrate(norms, rho)
        _write(path / "calibration.json", dict(seed=1742, rho=rho, norms=norms, lambda_aux=lam,
                                               rows=[i.tolist() for i in calibration]))
    print("training", path, "lambda", lam, "completed epochs", len(history), flush=True)
    pilot = getattr(args, "mlp_pilot", None)
    metric = "ndcg5" if fixed is not None or pilot or args.historical_beam or args.select_ndcg5 else "beam_hv"
    floor = floor_for_weight(args.accuracy_floor, fixed)
    if args.accuracy_floor is not None:
        metric = "beam_hv"
    reference = json.loads((path.parents[1] / "initial/validation-0.json").read_text())
    initial = reference[metric]
    while not (len(history) >= 1 if smoke else stopping(history, initial, metric, args.max_epochs, floor=floor)):
        epoch = len(history) + 1
        shuffle_key, sampling_key = epoch_seeds(seed, epoch)
        torch.manual_seed(sampling_key)
        if study5:
            policy_rng.manual_seed(1000000000 + sampling_key)
        batches = epoch_rows(n, seed, epoch)
        if smoke:
            batches = batches[0].split(37)
        if shutil.disk_usage(path).free < 2 * 1024**3:
            raise RuntimeError("Less than 2 GiB free before epoch. Preserve checkpoints and resume with more space.")
        checkpoint = pending if compact else path / f"epoch-{epoch}.pt"
        if compact and pending.exists() and history and sha256_file(pending)==history[-1]["validation"]["checkpoint"]:
            pending.unlink()  # crash between committing last.pt and rotating the pending copy
        if checkpoint.is_file():
            # The optimizer finished this epoch before validation or last.pt was committed.
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if (saved["meta"], saved["epoch"], saved["step"], saved["lambda_aux"]) != (
                    meta, epoch, step + len(batches), lam):
                raise RuntimeError("Interrupted epoch has incompatible weights")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            step, seen = saved["step"], n
            del saved
        else:
            start = time.monotonic()
            log_path = path / f"epoch-{epoch}.jsonl"
            offset, seen = resume_progress(partial, log_path, model, opt, policy_rng, device,
                                           meta, epoch, step, lam, batches)
            step += offset
            with log_path.open("a" if offset else "w", buffering=1) as log:
                for pos, idx in enumerate(batches[offset:], offset+1):
                    opt.zero_grad(set_to_none=True)
                    sft, aux = loss_pair(idx, step)
                    total = lam * aux if ablation == "no_sft" else sft + lam * aux
                    diag = {}
                    if study5 and (pos == 1 or pos % 32 == 0):
                        diag = section5.gradients(model, sft, aux, lam, args.detach_conditioner)
                        if step == 0 and args.injection == "hypernetwork" and not diag["conditioner"]["low_rank_b_grad"]:
                            raise RuntimeError("Hypernetwork receives no initial auxiliary gradient")
                    if pilot or "detach" in flags:
                        paired_backward(model, sft, lam * aux, pilot == "detach" or "detach" in flags)
                    else:
                        total.backward()
                    norm = torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
                    opt.step()
                    step += 1
                    seen += len(idx)
                    row = dict(epoch=epoch, batch=pos, step=step, seen=seen,
                               shuffle_seed=shuffle_key, sampling_seed=sampling_key, sft=sft.item(), auxiliary=aux.item(),
                               loss=total.item(), grad=norm.item(), seconds=time.monotonic()-start)
                    if study5:
                        row.update(lambda_aux=lam, weighted_aux=lam*row["auxiliary"])
                        if diag:
                            row["gradients"] = diag
                    if method != "sft" and bands is None and not (study5 and args.path_sampler in ("policy", "target")):
                        row["curriculum_alpha"] = curriculum.alpha(step - 1)
                    print(json.dumps(row, allow_nan=False), file=log)
                    if (args.loss and args.snapshot_every and pos < len(batches)
                            and pos % args.snapshot_every == 0):
                        _save(partial, capture_progress(model, opt, policy_rng, device, meta, epoch,
                                                        step, lam, pos, seen))
                    if pos == 1 or pos % 32 == 0 or pos == len(batches):
                        print(path.name, row, flush=True)
            if seen != n:
                raise RuntimeError("Incomplete epoch")
        payload = dict(meta=meta, step=step, epoch=epoch, model=model.state_dict(), lambda_aux=lam)
        if not checkpoint.is_file():
            _save(checkpoint, dict(payload, optimizer=opt.state_dict()))
        # Evaluator returns NumPy scalars. Keep the restart file weights_only compatible.
        validation = json.loads(json.dumps(validate(model, path, step, checkpoint), allow_nan=False))
        history.append(dict(epoch=epoch, step=step, train_rows=seen, ndcg5=validation["ndcg5"], beam_hv=validation["beam_hv"],
                            beam_tail_ndcg=validation["tail_ndcg"], validation=validation))
        if args.accuracy_floor is not None:
            ratios = relative_accuracy(validation, reference["ndcg"])
            history[-1]["accuracy_ratio"] = ratios[-1]
            history[-1]["ratios_to_sft"] = ratios
        selected = select_epoch(history, metric, floor=floor)
        if selected is history[-1]:
            save_best(checkpoint, path / "best.pt", validation["checkpoint"])
        _save(latest, dict(payload, history=history, optimizer=opt.state_dict()))
        _write(path / "history.json", history)
        if compact:
            pending.unlink()
        partial.unlink(missing_ok=True)
        print("validated epoch", epoch, path, "selected", selected and selected["epoch"], flush=True)
    best = select_epoch(history, metric, floor=floor)
    if best is None:
        best_accuracy = max(row["validation"].get("points", [row["validation"]])[-1]["ndcg"] for row in history)
        result = dict(status="no_feasible_checkpoint", meta=meta, epochs=len(history), steps=step,
                      lambda_aux=lam, best=None, best_accuracy=best_accuracy, final=history[-1])
        _write(path / "result.json", result)
        return result
    best_file = path / "best.pt"
    if not best_file.exists() and not compact:
        save_best(path / f"epoch-{best['epoch']}.pt", best_file, best["validation"]["checkpoint"])
    if sha256_file(best_file) != best["validation"]["checkpoint"]:
        raise RuntimeError("Selected checkpoint differs from its evaluated weights")
    model.load_state_dict(torch.load(path / "best.pt", weights_only=True, map_location="cpu")["model"])
    control = [] if not conditional else control_probe(model, inputs, trie, val, device, tau,
                            band=None if bands is None else bands[1], reward=reward, factors=factors)
    result = dict(meta=meta, control=control, epochs=len(history), steps=step, lambda_aux=lam, best=best, final=history[-1])
    _write(path / "result.json", result)
    return result


@torch.inference_mode()
def historical_validation(model, batches, grid, checkpoint, manifest):
    """Use native TIGER Beam-5 with observed items eligible, including at initialization."""
    digest = sha256_file(checkpoint) if isinstance(checkpoint, Path) else checkpoint
    points = []
    for w in grid:
        hits = []
        for batch in batches:
            b = batch if w is None else dict(batch, omega=w)
            sid = model.generate(b, num_beams=5, num_return_sequences=5,
                                 constrain_valid_sequences=True, exclude_seen_items=False)
            hits.append((sid == b["target_token_ids"][:, None, :]).all(-1))
        hit = torch.cat(hits)
        discount = torch.arange(2, 7, device=hit.device, dtype=torch.float64).log2().reciprocal()
        ndcg = (hit * discount).sum(1).mean().item()
        points.append(dict(omega=w, ndcg5=ndcg, users=len(hit), split="validation",
                           checkpoint=digest, input_manifest_sha256=manifest, num_beams=5,
                           exclude_seen_items=False, beam_normalization="eligible_children"))
    return dict(ndcg5=float(np.mean([p["ndcg5"] for p in points])), checkpoint=digest,
                points=points, beam_hv=None, tail_ndcg=None)


def check_options(args):
    if args.reward_cache and (not args.loss or args.loss == "sft" or args.sequential_study):
        raise ValueError("The geometric reward cache requires a single F1 loss")
    if args.test_beams < 20 or (args.test_beams != 20 and not args.loss):
        raise ValueError("Test Beam must cover top-20 and use the single-loss protocol")
    if not 0 <= args.exploration_epsilon <= 1 or (args.path_sampler != "policy" and args.exploration_epsilon != .1):
        raise ValueError("Exploration is defined only for policy sampling")
    if args.auxiliary_draws < 1 or (args.path_sampler not in ("policy", "target") and args.auxiliary_draws != 3):
        raise ValueError("Use a positive number of draws for policy or target")
    if args.snapshot_every < 0:
        raise ValueError("Invalid snapshot period")
    if args.loss == "sft" and (args.section5 or args.fixed_omega is not None or
            args.injection != "decoder_additive" or args.encoding != "raw" or args.tau != 8):
        raise ValueError("SFT-only is unconditional and has no auxiliary options")
    if getattr(args, "section5", False):
        if not args.loss or args.fixed_omega is not None or args.sequential_study:
            raise ValueError("Section 5 requires single-loss conditional F1 training")
    elif (getattr(args, "rho", 1.) != 1. or getattr(args, "detach_conditioner", False)
          or getattr(args, "path_sampler", "curriculum") != "curriculum"
          or getattr(args, "omega_distribution", "uniform") != "uniform"):
        raise ValueError("Section 5 options require --section5")
    if args.num_beams < args.num_return_sequences:
        raise ValueError("Beam width must cover the requested list length")
    if args.loss:
        if args.accuracy_floor is None or args.select_ndcg5 or args.historical_beam:
            raise ValueError("Single-loss runs require --accuracy-floor and the shared validation protocol")
        if args.sequential_study and args.sequential_study != args.loss:
            raise ValueError("Sequential study and --loss must match")
        if any((args.linear, args.hierarchical, args.exp_pilot, args.mlp_pilot, args.pareto_cache,
                args.ablation, args.reward_pair)) or args.tau != 8:
            raise ValueError("Single-loss queues support geometric and sequential studies")
    elif args.accuracy_floor is not None or args.num_beams != 10 or args.num_return_sequences != 10 or args.sequential_study == "tb":
        raise ValueError("Use --loss for the new protocol")
    fixed = getattr(args, "fixed_omega", None)
    pilot = getattr(args, "mlp_pilot", None)
    historical = getattr(args, "historical_beam", False)
    pair = getattr(args, "reward_pair", None)
    ablation = getattr(args, "ablation", None)
    if ablation and (ablation not in ABLATIONS or not historical or fixed is not None or pair):
        raise ValueError("Ablations require historical conditional F1 training")
    if pair and (not historical or fixed is not None or pair not in PAIRS):
        raise ValueError("Pairs use the historical MOGFN protocol")
    allowed = ("output_concat",) if pair or ablation else ("output_concat", "decoder_film", "output_film", "hypernetwork")
    if historical and (pilot or args.linear or args.sequential_study or args.tau != 8 or
                       (fixed is None and (args.injection not in allowed or args.encoding != "raw"))):
        raise ValueError("Historical comparison requires fixed or supported raw conditioning at tau=8")
    if pilot and (fixed is not None or args.linear or args.sequential_study or
                  (args.injection, args.encoding, args.tau) != ("output_concat", "raw", 8)):
        raise ValueError("MLP pilot requires geometric output_concat raw, tau=8")
    if fixed is not None and (not 0 <= fixed <= 1 or getattr(args, "linear", False)
                              or getattr(args, "sequential_study", False) or args.tau != 8
                              or args.injection != "decoder_additive" or args.encoding != "raw"):
        raise ValueError("Fixed omega requires F1, tau=8 and no conditioning options")
    if (args.hierarchical or args.pareto_cache or args.exp_pilot) and (historical or args.tau != 8):
        raise ValueError("These studies use the Beam-10 protocol and the default reward power")
    if args.pareto_cache and (args.injection, args.encoding) != ("decoder_additive", "raw"):
        raise ValueError("Survival and Depth are unconditional")
    if (args.sequential_study or args.exp_pilot) and (
            (args.tau, args.injection, args.encoding) != (8., "output_concat", "raw") or args.select_ndcg5):
        raise ValueError("Paired studies require Output Concat Raw, tau=8 and grid HV")
    if args.metrics_only_validation and (args.exp_pilot or args.pareto_cache or (fixed is not None and not args.loss) or historical):
        raise ValueError("Metrics-only validation applies to conditional Beam-10 sweeps without a paired audit")
    args.max_epochs = 40 if args.exp_pilot else MAX_EPOCHS


def run(args):
    check_options(args)
    fixed, pilot = args.fixed_omega, args.mlp_pilot
    historical, pair, ablation = args.historical_beam, args.reward_pair, args.ablation
    inputs = load_inputs("beauty", "tiger", args.root)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    n = 64 if args.smoke else len(dataset)
    reward_cache = None
    if args.reward_cache:
        spec = cache_identity(inputs.manifest_sha256, args.root, n, inputs.tokens)
        reward_cache = RewardCache(args.reward_cache, spec)
    inputs.teacher.to(args.device).eval().requires_grad_(False)
    trie = EligibleTrie(inputs.tokens, args.device)
    raw = inputs.dm.val_dataloader()
    rows = range(len(raw.dataset))
    if args.exp_pilot:
        paired_audit.verify_validation(args.root / "inputs/beauty/validation.parquet")
        tune, audit = paired_audit.split_index(len(raw.dataset))
        rows = tune.tolist()
    size = (256 if args.loss else 8) if args.smoke else len(rows)
    val = DataLoader(raw.dataset, sampler=rows[:size], collate_fn=raw.collate_fn,
                     batch_size=512, num_workers=0)
    pop = pd.read_parquet(args.root / "inputs/beauty/item_features.parquet").set_index("item_id").pop_train
    seeds = [42] if args.smoke else list(SEEDS)
    out = args.output.resolve()
    study = getattr(args, "sequential_study", False)
    if study is True:
        study = "prefix_ce"
    cells = sequential_front.STUDIES[study] if study else classic_cells(args.loss)
    if getattr(args, "linear", False):
        if study or args.tau != 8:
            raise ValueError("Linear requires curriculum and tau=8")
        cells = LINEAR_CELLS
    if pilot:
        seeds, cells = [42], [("F1", "prefix_ce")]
    ranks = None
    if args.pareto_cache:
        ranks, rank_manifest = pareto_cache.load_ranks(inputs, args.pareto_cache, n)
        cells = RANK_CELLS
    elif args.hierarchical:
        cells = HIERARCHICAL_CELLS
    elif args.exp_pilot:
        seeds, cells = [42], [("F1", "prefix_ce"), ("exp", "prefix_ce")]
    factors = None
    if pair:
        cells = [(pair, method) for _, method in CELLS]
        factors = BeautyRewards(inputs, args.root, args.device)
    config = dict(dataset="beauty", backbone="tiger", seeds=seeds, cells=[list(x) for x in cells],
                  min_epochs=MIN_EPOCHS, max_epochs=args.max_epochs, patience=PATIENCE, improvement=0.0,
                  monitor=MONITOR, batch_size=BATCH, lr=BASE_LR["tiger"], weight_decay=.01,
                  clip=.5, objective="SFT + lambda * auxiliary", rho=1, calibration_seed=1742,
                  calibration_batches=1 if args.smoke else 5, calibration_batch_size=32 if args.smoke else BATCH,
                  dropout=False, conditional=True,
                  optimizer="AdamW", train_rows=n, validation_rows=size, beam_width=10, split="validation",
                  normalization="eligible_children", architecture=dict(injection=args.injection, encoding=args.encoding), smoke=args.smoke,
                  source={str(file.relative_to(Path.cwd())) if file.is_absolute() else str(file):sha256_file(file) for file in (
                      Path(__file__), Path(__file__).with_name("pareto_pilot.py"),
                      Path(__file__).with_name("rt_model.py"), Path("flowrec/models/tiger.py"),
                      Path(__file__).with_name("train.py"), Path(curriculum.__file__),
                      Path("scripts/mor_amazon/inputs.py"), Path(__file__).with_name("inputs.py"),
                      Path("scripts/mor_amazon/train.py"), Path("scripts/beauty_conditional/evaluate.py"))})
    config.update(sampler="sasrec_curriculum", curriculum_steps=curriculum.STEPS,
                  alpha_start=-1, alpha_end=1, group_size=1+curriculum.NEGATIVES, include_positive=True,
                  num_negative_samples=curriculum.NEGATIVES, replacement=False, exclude_history=True,
                  conditioner_init_seed="run seed", epoch_rng="2*(1000*seed+epoch) + [0:shuffle,1:sampling]",
                  selection_rule=SELECTION_RULE, omega_train="uniform per history",
                  omega_validation=list(GRID), tau=args.tau, input_manifest=inputs.manifest_sha256,
                  reward=f"(S^w V^(1-w))^{args.tau:g}")
    if args.metrics_only_validation:
        config["metrics_only_validation"] = True
    if args.select_ndcg5:
        config.update(monitor="val/mean_ndcg@5", selection_rule="max_mean_ndcg5_then_earliest")
    if ranks is not None:
        config.update(conditional=False, architecture={}, reward="inverse_rank", tau=None,
                      omega_train=None, omega_validation=[None], conditioner_init_seed=None,
                      cache=rank_manifest)
    if args.hierarchical:
        config.update(reward="F1(i,w) * F1_group(g,1) / F1_group(g,w)", group_prefix_length=1)
    if args.exp_pilot:
        config.update(reward={"F1": "(S^w V^(1-w))^8", "exp": "exp(w * z/T) * V^(8*(1-w))"},
                      temperature_exp=paired_audit.EXP_T, partition="validation_tune_11182_v1", audit_n=len(audit))
    for enabled, module in ((args.hierarchical, hierarchical_reward), (args.exp_pilot, paired_audit),
                            (ranks is not None, pareto_cache)):
        if enabled:
            source = Path(module.__file__).resolve()
            config["source"][str(source.relative_to(Path.cwd()))] = sha256_file(source)
    if fixed is not None:
        config.update(conditional=False, fixed_omega=fixed, architecture=dict(fixed_omega=fixed),
                      monitor="val/mean_ndcg@5", selection_rule="max_mean_ndcg5_then_earliest",
                      conditioner_init_seed=None, omega_train=fixed, omega_validation=[None])
    if pilot:
        config.update(mlp_pilot=pilot, monitor="val/mean_ndcg@5",
                      selection_rule="max_mean_ndcg5_then_earliest",
                      calibration="full gradients before SFT blocking")
    if historical:
        config.update(historical_beam=True, beam_width=5, test_beam_width=20,
                      generation_exclude_seen_items=False, monitor="val/mean_ndcg@5",
                      selection_rule="max_mean_ndcg5_then_earliest")
        batches = [_move(b, args.device) for b in DataLoader(raw.dataset, sampler=range(size),
                   collate_fn=raw.collate_fn, batch_size=1536, num_workers=0)]
    if ablation:
        flags = ablation.split("+")
        config.update(ablation=ablation, rho=2. if ablation == "lambda2" else 1.,
                      mlp_lr=config["lr"] * (10 if "mlp_lr10" in flags else 1),
                      mlp_last_weight="linear_default" if "random_head" in flags else "zero",
                      sft_to_mlp="detach" not in flags and ablation != "no_sft",
                      sft_to_backbone=ablation != "no_sft")
        if ablation == "no_sft":
            config["objective"] = "lambda * auxiliary"
    if cells == LINEAR_CELLS:
        config["reward"] = "(w*S+(1-w)*V)^8"
        file = Path(__file__).with_name("linear_reward.py").resolve()
        config["source"][str(file.relative_to(Path.cwd()))] = sha256_file(file)
    if pair:
        config.update(reward_pair=pair, reward="(left^w right^(1-w))^8")
        for name in ("scripts/beauty_conditional/reward_pairs.py", "flowrec/rewards/interaction.py",
                     "flowrec/rewards/similarity.py", "flowrec/ft_methods/gflow/factorized_cache.py"):
            config["source"][name] = sha256_file(Path(name))
    if study:
        if (args.tau, args.injection, args.encoding) != (8., "output_concat", "raw"):
            raise ValueError("The paired sequential study uses raw output_concat and tau=8 for F1")
        for key in ("curriculum_steps", "alpha_start", "alpha_end", "num_negative_samples"):
            del config[key]
        config.update(sampler="target_iid", replacement=True, auxiliary_draws=sequential_front.DRAWS,
                      group_size=1+sequential_front.DRAWS, gold_role="sft_only", probe="target_iid",
                      k=sequential_front.K, rank_weights="normalized 1/log2(rank+1)",
                      reward={"F1": config["reward"], "ray": "single u=1-w",
                              "integrated": "u density 2*(w*(1-u)+(1-w)*u)"},
                      tau=None, tau_by_reward={"F1": args.tau, "ray": None, "integrated": None})
        for name in ("sequential_front.py", "pareto_cache.py", "pareto_ranks.cpp"):
            file = Path(__file__).with_name(name).resolve()
            config["source"][str(file.relative_to(Path.cwd()))] = sha256_file(file)
    if args.loss:
        config.update(loss=args.loss, accuracy_floor=args.accuracy_floor,
                      beam_width=args.num_beams, num_return_sequences=args.num_return_sequences,
                      test_beam_width=args.test_beams, test_num_return_sequences=20,
                      generation_exclude_seen_items=True, monitor=MONITOR, selection_rule=CONSTRAINED_RULE)
        for name in ("flowrec/models/sid_beam.py", "scripts/beauty_conditional/pareto_test.py"):
            config["source"][name] = sha256_file(name)
    if getattr(args, "section5", False):
        config.update(section5.metadata(args))
        key = "scripts/beauty_conditional/section5.py"
        config["source"][key] = sha256_file(key)
        if args.path_sampler in ("policy", "target"):
            for key in ("curriculum_steps", "alpha_start", "alpha_end", "num_negative_samples"):
                del config[key]
    if args.loss == "subtb":
        config.update(subtb_lambda=1., subtb_segments="all")
    if args.loss == "sft":
        config.update(conditional=False, architecture={}, conditioner_init_seed=None,
                      omega_train=None, omega_validation=[None], reward=None, tau=None,
                      objective="SFT", sampler="gold", group_size=1, num_negative_samples=0,
                      rho=None, calibration_batches=0, calibration_batch_size=0, calibration_seed=None)
        for key in ("curriculum_steps", "alpha_start", "alpha_end"):
            del config[key]
    if reward_cache is not None:
        config["reward_cache"] = reward_cache.manifest
    config.update(protocol_version="mogfn-eligible-v2",
                  runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                               cuda=torch.version.cuda, requirements=sha256_file("requirements.txt")),
                  strict_constraints=True, constrain_valid_sequences=True,
                  archive_epochs=bool(args.archive_epochs or not args.loss),
                  snapshot_every=args.snapshot_every if args.loss else 0,
                  packed_candidates=bool(args.loss and not args.unpacked_candidates))
    for file in sorted(Path("flowrec/ft_methods/mogfn").glob("*.py")):
        config["source"][str(file)] = sha256_file(file)
    for module in ("sid_decoding", "pareto", "mogfn_metrics"):
        file = Path("flowrec/evaluation") / (module + ".py")
        config["source"][str(file)] = sha256_file(file)
    if (out / "config.json").exists():
        if json.loads((out / "config.json").read_text()) != config:
            raise RuntimeError("Refusing to mix different training configurations")
    else:
        _write(out / "config.json", config)

    def validate(model, directory, step, checkpoint):
        if historical:
            native = model if step and fixed is None else model.base
            grid = config["omega_validation"] if step else [None]
            result = historical_validation(native, batches, grid, checkpoint, inputs.manifest_sha256)
            assert all(p["users"] == size for p in result["points"])
            directory.mkdir(parents=True, exist_ok=True)
            _write(directory / f"validation-{step}.json", result)
            print("Beam-5 validation", step, result["ndcg5"], flush=True)
            return result
        if args.loss and not (step and config["conditional"]):
            from scripts.beauty_conditional.evaluate import Evaluator
            ev = Evaluator(inputs, model, val, f"step-{step}", "validation", checkpoint,
                           directory, 42, num_beams=args.num_beams, num_return_sequences=args.num_return_sequences)
            result = ev.point("beam", metrics_only=args.metrics_only_validation)
            if result["users"] != size:
                raise RuntimeError("Incomplete validation")
            result["beam_hv"] = result["ndcg"] * result["novelty"]
            _write(directory / f"validation-{step}.json", result)
            return result
        if step and config["conditional"]:
            rows = evaluate_grid(inputs, model, val, run=f"step-{step}", split="validation",
                                 checkpoint=checkpoint, output_dir=directory, omegas=GRID,
                                 decoders=("beam",), normalized=True,
                                 metrics_only=args.metrics_only_validation, num_beams=args.num_beams,
                                 num_return_sequences=args.num_return_sequences)
            hv, tail = selection(rows)
            assert all(row["users"] == size for row in rows)
            assert [r["omega"] for r in rows] == list(GRID)
            result = dict(ndcg5=float(np.mean([r["ndcg5"] for r in rows])), beam_hv=hv, tail_ndcg=tail, checkpoint=rows[0]["checkpoint"], points=rows)
            _write(directory / f"validation-{step}.json", result)
            print("validation", step, "mean_ndcg5", result["ndcg5"], "HV", hv, flush=True)
            return result
        return evaluate(inputs, model, val, pop, directory, step, checkpoint)

    if not (out / "initial/validation-0.json").exists():
        base = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False).to(args.device).eval()
        validate(base, out / "initial", 0, "SFT-" + inputs.manifest_sha256)
        del base
    # Both token variants start independent of omega and seed, but differ from SFT.
    if args.injection in ("encoder_token", "decoder_token"):
        model = RTConditionalTiger(inputs.model, **config["architecture"]).to(args.device).eval()
        evaluate_grid(inputs, model, val, run="initial-token", split="validation",
                      checkpoint="SFT-" + inputs.manifest_sha256, output_dir=out,
                      omegas=(.5,), decoders=("beam",), num_beams=args.num_beams,
                      num_return_sequences=args.num_return_sequences)
        del model
    bands = None
    if study:
        def ordered_training():
            for start in range(0, n, 512):
                rows = list(range(start, min(start + 512, n)))
                data = collate(rows)
                if data["example_indices"].tolist() != rows:
                    raise ValueError("Training cache index mismatch")
                yield data
        bands = (sequential_front.build_band(inputs, ordered_training(), n, args.device),
                 sequential_front.build_band(inputs, val, size, args.device))
    finished = []
    for seed in seeds:
        for reward, method in cells:
            name = f"{reward}_{method}" if reward else "sft"
            path = out / f"seed-{seed}" / name
            path.mkdir(parents=True, exist_ok=True)
            _write(out / "status.json", dict(current=str(path), completed=finished))
            result = path / "result.json"
            if not result.exists():
                train_cell(inputs, trie, collate, n, validate, path, seed, method, args, val,
                           reward=reward, bands=bands, factors=factors, ranks=ranks, reward_cache=reward_cache)
            record = json.loads(result.read_text())
            meta = record["meta"]
            if (meta["seed"], meta["reward"], meta["method"], meta["config"]) != (
                    seed, reward, method, sha256_file(out / "config.json")):
                raise RuntimeError(f"Result does not belong to this training run: {path}")
            if record.get("status") == "no_feasible_checkpoint":
                if record["best"] is not None or (path / "best.pt").exists():
                    raise RuntimeError("Unexpected checkpoint on infeasible run")
            elif sha256_file(path / "best.pt") != record["best"]["validation"]["checkpoint"]:
                raise RuntimeError("Broken best checkpoint")
            finished.append(record)
            _write(out / "summary.json", finished)
    _write(out / "status.json", dict(current=None, completed=finished))
    if args.exp_pilot and not args.smoke and not (out / "paired/audit.json").exists():
        paired_audit.audit_selected(inputs, raw, pop, out, config, finished, tune, audit, args.device, args.root)
    print("Completed", len(finished), "training runs", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@", allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tau", type=float, default=8., choices=(.25, 1., 8.))
    p.add_argument("--injection", choices=INJECTIONS, default="decoder_additive")
    p.add_argument("--encoding", choices=ENCODINGS, default="raw")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--loss", choices=(*sequential_front.STUDIES, "subtb", "sft"))
    p.add_argument("--section5", action="store_true")
    p.add_argument("--test-beams", type=int, default=20)
    p.add_argument("--reward-cache", type=Path)
    p.add_argument("--auxiliary-draws", type=int, default=3)
    p.add_argument("--exploration-epsilon", type=float, default=.1)
    p.add_argument("--archive-epochs", action="store_true", help="Keep all epoch snapshots in addition to best/last")
    p.add_argument("--snapshot-every", type=int, default=32, help="Checkpoint every N batches (0 disables partial saves)")
    p.add_argument("--unpacked-candidates", action="store_true", help="Use separate T5 decoder rows for parity checks")
    p.add_argument("--rho", type=float, default=1., choices=section5.RHOS)
    p.add_argument("--detach-conditioner", action="store_true")
    p.add_argument("--omega-distribution", default="uniform", choices=section5.DISTRIBUTIONS)
    p.add_argument("--path-sampler", default="curriculum", choices=section5.SAMPLERS)
    p.add_argument("--accuracy-floor", type=float, choices=(.95, .98))
    p.add_argument("--num-beams", type=int, default=10)
    p.add_argument("--num-return-sequences", type=int, choices=(10, 20), default=10)
    mode.add_argument("--linear", action="store_true", help="Linear curriculum ablation at tau=8")
    mode.add_argument("--fixed-omega", type=float, help="Train unconditioned TIGER with a fixed geometric reward weight")
    mode.add_argument("--mlp-pilot", choices=("control", "detach"))
    p.add_argument("--historical-beam", action="store_true")
    mode.add_argument("--reward-pair", choices=PAIRS)
    mode.add_argument("--ablation", choices=ABLATIONS)
    p.add_argument("--smoke", action="store_true")
    mode.add_argument("--sequential-study", nargs="?", const="prefix_ce", choices=sequential_front.STUDIES,
                   help="Paired sequential Pareto targets and F1 control with three iid target paths")
    mode.add_argument("--hierarchical", action="store_true", help="Use relevance mass at the first SID")
    mode.add_argument("--pareto-cache", type=Path, help="Train Survival and Depth from a verified rank cache")
    mode.add_argument("--exp-pilot", action="store_true", help="Compare F1 with logit scaling on split validation")
    p.add_argument("--metrics-only-validation", action="store_true",
                   help="Skip per-user Parquet files at each conditional Beam-10 training epoch")
    p.add_argument("--select-ndcg5", action="store_true", help="Select by mean NDCG@5 with Beam-10")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    with _lock(args.output):
        run(args)
