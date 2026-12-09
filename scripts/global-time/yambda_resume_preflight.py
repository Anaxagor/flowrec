"""Check the existing Yambda 500M GPT-2 training state before changing its microbatch."""
from __future__ import annotations

from collections import Counter
from copy import copy
import json
import math
from pathlib import Path


def _read_checkpoint(path, cell):
    import torch

    # Workers publish .pt via os.replace. Keep a single file generation open even
    # if a worker saves again while verification is running. Its .json sidecar
    # is written separately and is not authoritative.
    with path.open("rb") as stream:
        payload = torch.load(stream, map_location="cpu", weights_only=False)
    method = "gflow" if cell["arm"] == "gflow" else "reward_distillation"
    if (payload.get("method_name") != method or payload.get("model_type") != "gpt2"
            or not payload.get("model_state_dict")):
        raise ValueError(f"Unexpected model or method in {path}")
    return payload


def _past_first_save(directory):
    # Both trainers save last.pt every 100 optimizer updates and at epoch end.
    for filename in ("performance.jsonl", "training_log.jsonl"):
        path = directory / filename
        if path.is_file():
            with path.open() as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # Last append may still be in flight.
                    if event.get("type") == "epoch_end" or event.get("optimizer_step", 0) >= 100:
                        return True
    return False


def verify_checkpoint(directory, cell, num_examples):
    """Return the action for one run. Never fall back to init when saved training is missing."""
    from resumable_trainer import rebatch_progress

    directory = Path(directory)
    result = directory / "result.json"
    if result.is_file() and json.loads(result.read_text()).get("status") == "completed":
        return "completed"
    last = directory / "checkpoints/last.pt"
    best = last.with_name("best.pt")
    if not last.is_file():
        saved_training = last.with_suffix(".pt.json").exists() or _past_first_save(directory)
        if best.is_file():
            state = _read_checkpoint(best, cell)["trainer_state"]
            saved_training |= int(state["global_step"]) > 0
        # last.pt might have appeared during the reads above.
        if not last.is_file():
            if saved_training:
                raise RuntimeError(f"Training was recorded at {directory} but {last} is missing")
            return "init"
    if not all((directory / name).is_file() for name in
               ("identity.json", "resolved_config.json", "calibration.json")):
        raise RuntimeError(f"Checkpoint at {last} lacks its identity, configuration or calibration")
    weight_key = "fixed_gflow_weight" if cell["arm"] == "gflow" else "weight"
    calibration = json.loads((directory / "calibration.json").read_text())
    resolved = json.loads((directory / "resolved_config.json").read_text())
    weight = float(calibration[weight_key])
    if (not math.isfinite(weight) or weight != float(resolved["calibration"][weight_key])
            or float(calibration["target_grad_ratio"]) != cell["rho"]):
        raise ValueError(f"Saved calibration differs from training at {directory}")

    payload = _read_checkpoint(last, cell)
    if not payload.get("optimizer_state_dict") or "method_state_dict" not in payload:
        raise RuntimeError(f"Incomplete optimizer or method state at {last}")
    accumulation = int(payload["epoch_progress"]["gradient_accumulation_steps"])
    if accumulation not in (8, 16):
        raise ValueError(f"Unknown gradient accumulation {accumulation} at {last}")
    saved_batch = 2048 // accumulation
    rebatch_progress(payload, old_batch=saved_batch, new_batch=256, num_examples=num_examples,
                     seed=cell["seed"])
    state, progress = payload["trainer_state"], payload["epoch_progress"]
    if state.get("best_metric") is not None:
        best_state = _read_checkpoint(best, cell)["trainer_state"]
        same_best = (best_state["best_epoch"], best_state["best_metric"]) == (
            state["best_epoch"], state["best_metric"])
        # Validation can atomically publish a new best before the corresponding
        # epoch-end last.pt is visible, including while this preflight is reading.
        newer_best = (best_state["best_epoch"] > state["best_epoch"]
                      and best_state["global_step"] >= state["global_step"]
                      and best_state["best_metric"] > state["best_metric"])
        if not (same_best or newer_best):
            raise ValueError(f"Validation-best checkpoint differs from the best recorded at {last}")
    consumed = min(num_examples, progress["completed_batches"] * saved_batch)
    epoch = int(state["epoch"]) + 1
    if progress["epoch_complete"]:
        position = f"epoch {epoch} completed"
    elif consumed == num_examples:
        position = f"epoch {epoch}: all examples consumed, validation pending"
    else:
        position = f"epoch {epoch}: next example {consumed + 1:,}/{num_examples:,} in shuffled order"
    print(f"{last}: {position}, optimizer update {state['optimizer_step']}, "
          f"saved microbatch {saved_batch}", flush=True)
    return "resume"


def verify_gflow_continuation(session, dm, cell):
    from gflow_finetune_yambda import run_directory
    from stage_training import gflow_entry

    directory = run_directory(session.output_root, cell)
    identity = directory / "identity.json"
    expected = {"cell": cell, "global_init": session.source_identity,
                "finetune_subset": session.config["finetune_subset"]}
    if identity.is_file() and json.loads(identity.read_text()) != expected:
        raise ValueError(f"GFlow source, selected rows or configuration changed at {directory}")
    n = len(dm.train_dataset)
    action = verify_checkpoint(directory, cell, n)
    if action == "resume":
        key = session.base.entry_identity(gflow_entry(cell), cell["seed"])
        if session.base.resumable_checkpoint(directory, key, n, session.args) is None:
            raise RuntimeError(f"GFlow runner rejected the saved checkpoint at {directory}")
    return action


def verify_continuations(session, dm):
    """Exercise both production cache/identity readers on CPU and inspect the whole grid."""
    import ce_finetune_yambda as ce
    import gflow_finetune_yambda as gflow
    from flowrec.ft_methods.gflow.factorized_cache import FactorizedRewardCache
    from yambda_ce_training import GlobalYambdaCEProfile, check_resume_identity

    model, dataset = session.source["model"], session.source["dataset"]
    profile = GlobalYambdaCEProfile(session, dm)
    student, _ = profile.load_initial_model(session.base, dataset, dm, session.config, session.config_path)
    caches = {name: FactorizedRewardCache(path) for name, path in profile.cache_dirs.items()}
    profile.verify_caches(session.base, dm, None, caches, student)
    del caches, student
    subset = session.config["finetune_subset"]
    print(f"Verified three reward payloads, catalog and {len(dm.train_dataset):,} sampled rows "
          f"(source indices SHA256 {subset['source_indices_sha256']})", flush=True)

    ce_session = copy(session)
    relative = session.output_root.relative_to(session.options.output_root.resolve())
    ce_session.output_root = session.options.output_root.resolve().parent / ce.EXPERIMENT / relative
    for arm, cells in (("gflow", gflow.cells(model, dataset)["gflow"]), ("ce", ce.cells(model, dataset))):
        actions = Counter()
        for index, cell in enumerate(cells):
            if arm == "gflow":
                action = verify_gflow_continuation(session, dm, cell)
            else:
                directory = check_resume_identity(ce_session, dm, cell)
                action = verify_checkpoint(directory, cell, len(dm.train_dataset))
            print(f"Verified {arm}[{index}]: {action}", flush=True)
            actions[action] += 1
        print(f"{arm}: {actions['resume']} resumable, {actions['completed']} completed, "
              f"{actions['init']} without saved optimizer updates", flush=True)
