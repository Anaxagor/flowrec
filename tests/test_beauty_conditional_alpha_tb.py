from types import SimpleNamespace

import pytest
import torch

from flowrec.ft_methods.calibration import calibrate_from_loss_pairs
from flowrec.ft_methods.gflow.losses.trajectory_balance import trajectory_balance_loss
from flowrec.ft_methods.sft.config import SFTConfig
from flowrec.ft_methods.sft.method import SFTMethod
from flowrec.models.sasrec import SASRec, SASRecConfig
from scripts.beauty_conditional.alpha_model import AlphaConditionalTiger
from scripts.beauty_conditional.alpha_tb import alpha_tb_step, build_sampler
from test_beauty_conditional_evaluation import tiny_tiger


class DenseOracle:
    def __init__(self):
        # Rows have distinct gradients across the catalog; one tail probability
        # falls well below the old terminal epsilon when alpha=8.
        self.base = torch.linspace(.1, .95, 360, dtype=torch.float64).reshape(3, 120)
        self.novelty = torch.linspace(.001, 1, 120, dtype=torch.float64).flip(0)

    def lookup(self, indices, items, alpha):
        log_r = self.base[indices].log() + alpha[:, None] * self.novelty.log()
        return log_r.gather(1, items - 1), log_r.logsumexp(1)


def setup_batch():
    inputs, base, batch = tiny_tiger()
    item2id = {f"{i:03d}": i + 1 for i in range(len(inputs.tokens))}
    inputs.dm = SimpleNamespace(semantic_ids=dict(zip(item2id, inputs.tokens)),
                                item2id=item2id, item_vocab_size=121)
    inputs.model = base
    inputs.teacher = SASRec(SASRecConfig(item_vocab_size=121, d_model=8, nhead=2,
                                         num_layers=1, dropout=0, pos_drop=0)).eval().requires_grad_(False)
    target = inputs.tokens[batch["target_item_ids"] - 1]
    batch.update(target_token_ids=target, target_token_mask=torch.ones_like(target, dtype=torch.bool),
                 example_indices=torch.tensor([2, 0]))
    return inputs, batch


def test_source_sampler_and_full_objective():
    inputs, batch = setup_batch()
    model = AlphaConditionalTiger(inputs.model).train()
    sampler = build_sampler(inputs)
    assert sampler.cfg.candidate_pool_size == 1024 and sampler.cfg.pool_strategy == "random_pool"
    assert sampler._use_easy_negatives(639) and not sampler._use_easy_negatives(640)
    cache = DenseOracle()
    generator = torch.Generator().manual_seed(7)
    out = alpha_tb_step(model, batch, cache, sampler, step=0, tb_weight=.017,
                        alpha=[0, 8], generator=generator)
    items = out.candidate_item_ids
    assert items.shape == (2, 4)
    assert torch.equal(items[:, 0], batch["target_item_ids"])
    for row, hist in zip(items.tolist(), batch["history_item_ids"].tolist()):
        assert len(set(row)) == 4 and not set(row[1:]).intersection(hist)
    ref_sft = SFTMethod(SFTConfig(compute_train_metrics=False)).compute_loss(inputs.model, batch)
    torch.testing.assert_close(out.sft_loss, ref_sft.loss)
    log_p = inputs.model.score_items_valid_actions(batch, candidate_token_ids=inputs.tokens[items - 1])
    log_r, log_z = cache.lookup(batch["example_indices"], items, out.alpha)
    expected_tb = trajectory_balance_loss(log_p.double(), log_r.exp(), log_z, reward_epsilon=0)[0]
    torch.testing.assert_close(out.tb_loss, expected_tb)
    torch.testing.assert_close(out.loss, out.sft_loss + .017 * expected_tb)
    out.loss.backward()
    assert model.conditioner[-1].weight.grad.norm() > 0
    assert model.base.model.shared.weight.grad.norm() > 0


def test_calibration_and_per_row_random_alpha():
    inputs, batch = setup_batch()
    model, sampler = AlphaConditionalTiger(inputs.model), build_sampler(inputs)
    cache = DenseOracle()
    generator = torch.Generator().manual_seed(23)
    seen = set()
    for _ in range(10):
        out = alpha_tb_step(model, batch, cache, sampler, step=640, tb_weight=None, generator=generator)
        seen.update(out.alpha.tolist())
        assert out.loss is None
    assert seen == {0, 1, 2, 4, 8}
    result = calibrate_from_loss_pairs([(out.sft_loss, out.tb_loss)], list(model.parameters()), target_ratio=.25)
    assert result["weight"] > 0 and result["effective_ratio_check"] == pytest.approx(.25)
    with pytest.raises(ValueError, match="cached alpha"):
        alpha_tb_step(model, batch, cache, sampler, step=0, tb_weight=1, alpha=[1, 3])
