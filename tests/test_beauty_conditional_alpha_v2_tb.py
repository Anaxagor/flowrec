import pytest
import torch
from torch.nn import functional as F

from scripts.beauty_conditional.alpha_tb import build_sampler
from scripts.beauty_conditional.alpha_v2_model import AlphaV2Tiger
from scripts.beauty_conditional.alpha_v2_tb import alpha_tb_step
from scripts.beauty_conditional.rt21_losses import valid_logp
from scripts.beauty_conditional.train import EligibleTrie, unique_history
from test_beauty_conditional_alpha_tb import setup_batch


class Oracle:
    def __init__(self, batch):
        self.items = torch.arange(1, 121)
        self.log_base = (self.items / 121.).log().double()
        self.log_novelty = ((121 - self.items) / 121.).log().double()
        self.histories = {int(row): history for row, history in
                          zip(batch["example_indices"], unique_history(batch))}

    def rows(self, rows, alpha):
        tables = []
        for row, exponent in zip(rows, alpha):
            table = 4 * self.log_base + exponent * self.log_novelty
            tables.append(table.masked_fill(torch.isin(self.items, self.histories[int(row)]), -torch.inf))
        return torch.stack(tables)

    def best_negative(self, rows, alpha, excluded):
        return self.rows(rows, alpha).scatter(1, excluded - 1, -torch.inf).argmax(1) + 1

    def lookup(self, rows, items, alpha):
        table = self.rows(rows, alpha)
        return table.gather(1, items - 1), table.logsumexp(1)


@pytest.mark.parametrize("alpha", ([0., 8.], 8.))
def test_weighted_ce_target_anchor_and_eligible_tb(alpha):
    inputs, batch = setup_batch()
    model = AlphaV2Tiger(inputs.model, inputs.tokens).eval()
    with torch.no_grad():
        model.conditioner[-1].weight.normal_(std=.2)
    sampler = build_sampler(inputs)
    cache = Oracle(batch)
    sampled = sampler.sample(batch, step=640, generator=torch.Generator().manual_seed(7))
    out = alpha_tb_step(model, batch, cache, sampler, step=640, alpha=alpha, tb_weight=.11,
                        generator=torch.Generator().manual_seed(7))
    alpha = torch.as_tensor(alpha).expand(2)
    assert torch.equal(out.alpha, alpha)
    kept = sampled.extra["candidate_item_ids"][:, :3]
    assert torch.equal(out.candidate_item_ids[:, :3], kept)
    rows = batch["example_indices"]
    dense = cache.rows(rows, alpha)
    expected_anchor = dense.scatter(1, kept - 1, -torch.inf).argmax(1) + 1
    assert torch.equal(out.candidate_item_ids[:, -1], expected_anchor)
    assert all(len(set(row.tolist())) == 4 for row in out.candidate_item_ids)

    # Independent forwards, one condition per example. This checks condition
    # expansion across candidate slots and the lack of per-batch weight scaling.
    expected_sft, expected_tb = [], []
    trie = EligibleTrie(inputs.tokens, "cpu")
    for j in range(2):
        one = {k: v[j:j+1] for k, v in batch.items()}
        with model.decoder_condition(alpha[j:j+1]):
            logits = model.base(one).logits
            expected_sft.append(F.cross_entropy(logits.transpose(1, 2), one["target_token_ids"]) / (1 + alpha[j]))
            lp = valid_logp(model.base, model.base.cache_history_encoding(one), trie, unique_history(one),
                            out.candidate_item_ids[j:j+1])
        rewards = dense[j, out.candidate_item_ids[j] - 1]
        expected_tb.append((dense[j].logsumexp(0) + lp - rewards).square().mean())
    torch.testing.assert_close(out.sft_loss, torch.stack(expected_sft).mean())
    torch.testing.assert_close(out.tb_loss, torch.stack(expected_tb).mean())
    torch.testing.assert_close(out.loss, out.sft_loss + .11 * out.tb_loss)
    out.loss.backward()
    assert model.conditioner[-1].weight.grad.norm() > 0
    assert model.base.model.shared.weight.grad.norm() > 0
