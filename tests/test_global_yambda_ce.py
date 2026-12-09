"""Global CE configurations must use the same audited source and targets as GFlow."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


GLOBAL = Path(__file__).resolve().parents[1] / "scripts/global-time"
sys.path.insert(0, str(GLOBAL))
import ce_finetune_yambda as ce
import gflow_finetune_yambda as gflow


@pytest.mark.parametrize("model,dataset,microbatch", [
    *((model, dataset, None) for model, dataset in product(("tiger", "gpt2"), (gflow.Y50, gflow.Y500))),
    ("gpt2", gflow.Y500, 256),
])
def test_ce_array_reuses_gflow_targets_and_selects_negative_only_ce(
        model, dataset, microbatch, tmp_path, monkeypatch):
    import yambda_gflow_inputs as inputs
    import yambda_ce_training as training

    trial = tmp_path / "teacher_trial.json"
    trial.write_text("{}")
    checkpoint = tmp_path / "global_init.pt"
    profile = SimpleNamespace(
        checkpoint=checkpoint, teacher_trial=trial, teacher_checkpoint=tmp_path / "teacher.pt",
        codebook=tmp_path / "codebook.pt", model_config={}, source_identity={"student": str(checkpoint)},
        run_config=lambda args: {"data": {}, "dataset": {"train_last_n": 128}, "model": {},
                                 "dataloader": {"train_batch_size": args.batch_size}},
    )
    dm = SimpleNamespace(train_dataset=range(16))
    monkeypatch.setattr(inputs, "load_profile", lambda *args: profile)
    monkeypatch.setattr(gflow, "load_prepared", lambda session: dm)
    checked_factors = []
    monkeypatch.setattr(gflow, "check_factor", lambda session, dm, name: checked_factors.append(name))

    pairs = list(product((.25, 1., 16.), (1., .1)))
    assert set(pairs) == {(row["power"], row["rho"]) for row in gflow.cells(model, dataset)["gflow"]}
    output = tmp_path / "results"
    suffix = Path(model) / dataset
    if dataset == gflow.Y500:
        suffix /= "sampled50"
    seen = []

    def check_training(args, entry, matched, base, *, profile):
        seen.append((entry["power"], entry["rho"]))
        session = profile.session
        assert profile.model_name == model and profile.dataset == entry["dataset"] == dataset
        assert entry["seed"] == 42 and training.ce.shared.combo_key(entry) == "sasrec_x_interaction_x_similarity"
        assert args.sampling == "reward_negatives" and args.estimator == "sampled" and args.num_samples == 3
        sampling = training.ce.shared.sampling_metadata(args)
        assert sampling["replacement"] and sampling["importance_correction"] is False
        assert sampling["calibration_sampling"] == "reward_negatives"
        assert profile.load_data(args, base, session.args, session.config, session.config_path) is dm
        assert profile.finetune_indices(object(), session.args) is None
        assert set(profile.cache_dirs.values()) == set(session.cache_dirs().values())
        assert session.checkpoint == checkpoint
        assert session.output_root == output / suffix
        assert session.cache_root == tmp_path / gflow.EXPERIMENT / suffix
        assert session.source_identity["split"] == "global_time"
        assert session.source_identity["last_n"] == 128
        if dataset == gflow.Y500:
            subset = session.source_identity["finetune_subset"]
            assert subset["per_user_random_n"] == 50 and subset["per_user_random_seed"] == 42
        else:
            assert not session.args.train_random_n
        if model == "gpt2" and dataset == gflow.Y500:
            actual = profile.matched_args(args, dataset, entry["seed"], matched)
            assert (actual.batch_size, actual.grad_accum) == ((256, 8) if microbatch else (128, 16))
            config = profile.build_run_config(base, dataset, actual)
            assert config["dataloader"]["train_batch_size"] == actual.batch_size
        directory = training.ce.run_dir_for(args, entry, dataset_root=session.output_root)
        (directory / "result.json").write_text('{"status": "completed"}')

    monkeypatch.setattr(training.ce, "run_entry", check_training)
    args = ["--model", model, "--dataset", dataset, "--output-root", str(output),
            "--workspace", str(tmp_path), "--device", "cpu"]
    if microbatch is not None:
        args.extend(["--train-micro-batch", str(microbatch)])
    for index in range(len(pairs)):
        ce.main(["ce", "--index", str(index), *args])
    assert seen == pairs
    expected_factors = ["sasrec", "interaction", "sim_hier" if model == "gpt2" else "similarity"]
    assert checked_factors == expected_factors * len(pairs)
    with pytest.raises(SystemExit):
        ce.main(["ce", "--index", "6", *args])


def test_ce_rebatch_checks_every_other_identity_field_and_resume_state(tmp_path):
    from yambda_ce_training import GlobalYambdaCEProfile

    session = SimpleNamespace(source={"model": "gpt2", "dataset": gflow.Y500},
        config={"method": {"component_keys": [], "reward": {"components": []}}},
        cache_dirs=dict, output_root=tmp_path, options=SimpleNamespace(train_micro_batch=256))
    profile = GlobalYambdaCEProfile(session, None)
    old = {"config": {"dataloader": {"train_batch_size": 128, "batch_size": 128},
                      "finetune_subset": {"source_indices_sha256": "original"}},
           "assets": {"factors.pt": {"bytes": 100}}, "trainer": {"gradient_accumulation_steps": 16}}
    new = deepcopy(old)
    new["config"]["dataloader"] = {"train_batch_size": 256, "batch_size": 256}
    new["trainer"]["gradient_accumulation_steps"] = 8
    marker = tmp_path / "identity.json"
    marker.write_text(json.dumps(old))
    profile.check_identity(marker, new)
    assert json.loads(marker.read_text()) == old  # the CPU preflight is read-only
    changed = deepcopy(new)
    changed["assets"]["factors.pt"]["bytes"] += 1
    with pytest.raises(RuntimeError, match="assets"):
        profile.check_identity(marker, changed)
    session.options.train_micro_batch = None
    with pytest.raises(RuntimeError, match="changed"):
        profile.check_identity(marker, new)
    session.options.train_micro_batch = 256
    marker.write_text(json.dumps(new))
    profile.check_identity(marker, new)
    # A retry after identity.json was updated can still find a 128x16 checkpoint.
    payload = {"trainer_config": {"gradient_accumulation_steps": 16},
               "epoch_progress": {"version": 1, "epoch_complete": False, "completed_batches": 16,
                                  "epoch_batch_limit": 32, "gradient_accumulation_steps": 16,
                                  "seed": 42, "rng_state": {"torch": "saved stream"}},
               "trainer_state": {"epoch": 0, "optimizer_step": 1, "global_step": 16}}
    converted = profile.resume_payload(payload, num_examples=4096, seed=42)
    assert converted["epoch_progress"]["completed_batches"] == 8
    assert converted["epoch_progress"]["epoch_batch_limit"] == 16
    assert converted["epoch_progress"]["rng_state"] == payload["epoch_progress"]["rng_state"]
    assert converted["trainer_state"]["optimizer_step"] == 1
