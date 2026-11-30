"""skip_all_negatives drops a training batch whose rollouts all miss the target."""

import torch

from flowrec.ft_methods.mini_one_rec.config import MiniOneRecConfig
from flowrec.ft_methods.mini_one_rec.method import MiniOneRecMethod
from flowrec.training import Trainer, TrainerConfig
from tests.test_mini_one_rec_sft_weight import ToyPolicy, _batch, _method


class MissPolicy(ToyPolicy):
    def generate(self, batch, *, num_return_sequences, **kwargs):
        target = batch["target_token_ids"]
        other = torch.tensor([[2, 2]], device=target.device, dtype=target.dtype).expand_as(target)
        sequences = [other for _ in range(int(num_return_sequences))]
        return torch.stack(sequences, dim=1)


def test_from_dict_defaults_skip_all_negatives_off():
    assert MiniOneRecConfig().skip_all_negatives is False
    assert MiniOneRecConfig.from_dict({"skip_all_negatives": True}).skip_all_negatives is True


def test_all_negative_train_batch_is_marked_skipped():
    method = _method(skip_all_negatives=True)
    output = method.compute_loss(MissPolicy(), _batch(), stage="train", step=3)

    assert output.extra["skip_batch"] is True
    assert output.extra["skip_reason"] == "all_negative"
    assert output.loss.detach().item() == 0.0
    assert output.loss.grad_fn is None


def test_all_negative_batch_still_trains_when_skip_is_off():
    output = _method(skip_all_negatives=False).compute_loss(MissPolicy(), _batch(), stage="train", step=0)

    assert "skip_batch" not in output.extra
    assert output.loss.grad_fn is not None


def test_validation_keeps_an_all_negative_batch():
    output = _method(skip_all_negatives=True).compute_loss(MissPolicy(), _batch(), stage="val", step=0)

    assert "skip_batch" not in output.extra


def test_a_natural_positive_keeps_the_batch():
    output = _method(skip_all_negatives=True).compute_loss(ToyPolicy(), _batch(), stage="train", step=0)

    assert "skip_batch" not in output.extra


def test_forced_target_counts_as_a_positive():
    method = _method(skip_all_negatives=True, force_ground_truth_in_group=True)
    output = method.compute_loss(MissPolicy(), _batch(), stage="train", step=0)

    assert "skip_batch" not in output.extra


def test_trainer_skips_the_batch_without_an_update():
    policy = MissPolicy()
    before = [param.detach().clone() for param in policy.parameters()]
    records = []
    trainer = Trainer.from_optimizer_config(
        model=policy,
        method=_method(skip_all_negatives=True),
        cfg=TrainerConfig(max_epochs=1, progress_bar=False, save_best=False, save_last=False),
        device="cpu",
        lr=0.1,
        logger=records.append,
    )
    trainer.train_one_epoch([_batch(), _batch()], epoch=0)

    assert trainer.state.global_step == 0
    assert sum(record.get("type") == "all_negative_batch_skipped" for record in records) == 2
    for param, old in zip(policy.parameters(), before):
        torch.testing.assert_close(param.detach(), old)
