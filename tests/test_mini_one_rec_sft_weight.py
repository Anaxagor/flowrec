"""MiniOneRec combines GRPO and an optional fixed-weight SFT term."""

import json
from pathlib import Path

import pytest
import torch

from flowrec.ft_methods.base import LOSS_COMPONENTS_KEY
from flowrec.ft_methods.mini_one_rec.config import MiniOneRecConfig
from flowrec.ft_methods.mini_one_rec.method import MiniOneRecMethod
from flowrec.models.base import RecModelOutput

TABLE = torch.tensor([[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]])
EXAMPLE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tiger_beauty_mini_one_rec_sample_rule_rank.json"


class ToyPolicy(torch.nn.Module):
    dense_supervision = "tokens"

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25))
        self.bias = torch.nn.Parameter(torch.zeros(8))
        self.register_buffer("item_semantic_ids", TABLE.clone())

    def forward(self, batch):
        ids = batch["target_token_ids"]
        batch_size, length = ids.shape
        logits = self.weight * torch.ones(batch_size, length, 8, device=ids.device)
        return RecModelOutput(logits=logits + self.bias)

    def generate(self, batch, *, num_return_sequences, **kwargs):
        target = batch["target_token_ids"]
        other = torch.tensor([[2, 2]], device=target.device, dtype=target.dtype).expand_as(target)
        sequences = [target, other]
        while len(sequences) < int(num_return_sequences):
            sequences.append(other)
        return torch.stack(sequences[: int(num_return_sequences)], dim=1)

    def score_item_tokens(self, batch, *, candidate_token_ids, candidate_token_mask):
        return self.weight * candidate_token_ids[:, :, 0].float().unsqueeze(-1).expand_as(
            candidate_token_ids
        )


def _batch():
    return {
        "target_token_ids": TABLE[2:3],
        "target_token_mask": torch.ones((1, 2), dtype=torch.bool),
        "target_item_ids": torch.tensor([3]),
        "history_item_ids": torch.tensor([[2]]),
        "history_mask": torch.ones((1, 1), dtype=torch.bool),
    }


def _method(**kwargs) -> MiniOneRecMethod:
    cfg = MiniOneRecConfig(
        num_rollouts=2,
        rollout_strategy="sample",
        rollout_constrain_valid_sequences=False,
        compute_train_metrics=False,
        compute_eval_metrics=False,
        evaluate_generation=False,
        **kwargs,
    )
    return MiniOneRecMethod(cfg)


def test_default_has_no_sft_term():
    output = _method().compute_loss(ToyPolicy(), _batch(), step=0)
    assert MiniOneRecConfig().sft_weight == pytest.approx(0.0)
    assert set(output.extra[LOSS_COMPONENTS_KEY]) == {"grpo"}


def test_fixed_sft_weight_is_added_to_the_loss():
    method = _method(sft_weight=2.0)
    output = method.compute_loss(ToyPolicy(), _batch(), step=0)
    components = output.extra[LOSS_COMPONENTS_KEY]
    assert set(components) == {"grpo", "sft"}
    expected = method.cfg.grpo_weight * components["grpo"] + 2.0 * components["sft"]
    assert torch.allclose(output.loss, expected)


def test_calibration_requests_are_rejected():
    assert MiniOneRecConfig.from_dict({"calibrate_sft_weight": False}).sft_weight == 0.0
    with pytest.raises(ValueError, match="calibrate_sft_weight"):
        MiniOneRecConfig.from_dict({"calibrate_sft_weight": True})


def test_repository_example_config_still_loads():
    method_cfg = json.loads(EXAMPLE_CONFIG.read_text())["method"]
    cfg = MiniOneRecConfig.from_dict(method_cfg)
    assert cfg.rollout_strategy == "sample"
    assert cfg.num_rollouts == 8
    assert cfg.normalize_rank_reward is False
    assert cfg.sft_weight == pytest.approx(0.2)


@pytest.mark.parametrize("normalize", [True, False])
def test_rule_rank_penalizes_negatives_by_rank(normalize: bool):
    method = MiniOneRecMethod(
        MiniOneRecConfig(num_rollouts=3, rank_reward_weight=0.5, normalize_rank_reward=normalize)
    )
    batch = {"target_token_ids": TABLE[:1]}
    trajectories = type("T", (), {"candidate_token_ids": TABLE[[0, 1, 2]].unsqueeze(0)})()
    rewards, _ = method._compute_rule_rank_rewards(batch, trajectories)

    penalty = 1.0 / torch.log(torch.tensor([3.0, 4.0]))
    if normalize:
        penalty = penalty / penalty.sum()
    torch.testing.assert_close(rewards[0], torch.cat([torch.ones(1), -0.5 * penalty]))
