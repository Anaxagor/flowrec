"""Safeguards for stopping live Yambda workers and reusing their canonical outputs."""
import json
from pathlib import Path
import sys

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS / "global-time"))
sys.path.insert(0, str(SCRIPTS / "exp7-ce-distillation"))
from yambda_resume_preflight import verify_checkpoint


@pytest.mark.parametrize("arm,method,weight_key", [
    ("gflow", "gflow", "fixed_gflow_weight"), ("ce", "reward_distillation", "weight")])
def test_verify_progress_during_and_after_rebatch(tmp_path, arm, method, weight_key):
    cell = {"arm": arm, "rho": 0.1, "seed": 42}
    assert verify_checkpoint(tmp_path, cell, 4097) == "init"
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    calibration = {weight_key: 0.003, "target_grad_ratio": 0.1}
    (tmp_path / "identity.json").write_text("{}")
    (tmp_path / "calibration.json").write_text(json.dumps(calibration))
    (tmp_path / "resolved_config.json").write_text(json.dumps({"calibration": calibration}))
    payload = {"model_type": "gpt2", "method_name": method, "model_state_dict": {"w": torch.ones(1)},
               "method_state_dict": {}, "optimizer_state_dict": {"state": {"w": {}}},
               "trainer_state": {"epoch": 2, "optimizer_step": 3, "global_step": 16,
                                 "best_epoch": 1, "best_metric": 0.1},
               "trainer_config": {"gradient_accumulation_steps": 16},
               "epoch_progress": {"gradient_accumulation_steps": 16, "completed_batches": 16,
                                  "epoch_batch_limit": 33, "rng_state": {}, "seed": 42,
                                  "version": 1, "epoch_complete": False}}
    torch.save(payload, directory / "last.pt")
    torch.save(payload, directory / "best.pt")
    (directory / "last.pt.json").write_text("{")  # diagnostics may still be written
    assert verify_checkpoint(tmp_path, cell, 4097) == "resume"
    torch.save({**payload, "trainer_state": {**payload["trainer_state"], "best_epoch": 2, "best_metric": .2}},
               directory / "best.pt")
    assert verify_checkpoint(tmp_path, cell, 4097) == "resume"
    payload["epoch_progress"].update(gradient_accumulation_steps=8, epoch_batch_limit=17, completed_batches=8)
    payload["trainer_config"]["gradient_accumulation_steps"] = 8
    torch.save(payload, directory / "last.pt")
    assert verify_checkpoint(tmp_path, cell, 4097) == "resume"
    payload["epoch_progress"]["completed_batches"] = 7
    torch.save(payload, directory / "last.pt")
    with pytest.raises(ValueError, match="optimizer boundary"):
        verify_checkpoint(tmp_path, cell, 4097)
    (directory / "last.pt").unlink()
    with pytest.raises(RuntimeError, match="last.pt is missing"):
        verify_checkpoint(tmp_path, cell, 4097)
    (tmp_path / "result.json").write_text('{"status":"completed"}')
    assert verify_checkpoint(tmp_path, cell, 4097) == "completed"
