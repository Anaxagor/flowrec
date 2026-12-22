import pandas as pd
import pytest
import torch

from flowrec.rewards.mix import MultiplicativeRewardModel
from flowrec.rewards.sasrec import SASRecRewardConfig, SASRecRewardModel
from flowrec.rewards.similarity import SimilarityRewardConfig, SimilarityRewardModel
from scripts.beauty_conditional.alpha_historical_cache import (
    DEFAULT_BUNDLE, catalog_base, legacy_module, train_journal, trajectories,
)


def test_rating_reference_excludes_heldout_and_keeps_initial_events():
    journal = pd.DataFrame(dict(user_id=[1, 1, 1, 1, 2, 2, 2], position=[0, 1, 2, 3, 0, 1, 2],
                                item_id=[4, 3, 2, 1, 4, 3, 2], rating=[2, 4, 1, 5, 3, 1, 5]))
    train = pd.DataFrame(dict(user_id=[1, 2], target_position=[1, 0]))
    expected = journal.iloc[[0, 1, 4]]
    pd.testing.assert_frame_equal(train_journal(journal, train), expected)
    journal.loc[[2, 3, 5, 6], "rating"] = 0
    pd.testing.assert_frame_equal(train_journal(journal, train), expected)


def test_sparse_product_matches_production_on_repeats_targets_and_unseen_items():
    path = DEFAULT_BUNDLE.parent / "amazon_log_source.py"
    if not path.is_file():
        pytest.skip("Requires the archived Beauty amazon_log module")
    legacy = legacy_module(path, "6f5fbac982ecf236e1f394d48ad672209c4b0aad466db3de740e2c819ad535eb")

    class Teacher(torch.nn.Module):
        def score_items(self, batch, candidate_item_ids=None):
            scores = torch.tensor([[-float("inf"), -2., -1., 1., 2.]]).expand(2, -1)
            return scores if candidate_item_ids is None else scores.gather(1, candidate_item_ids)

    c = SASRecRewardModel(Teacher(), SASRecRewardConfig(transform="softplus"))
    i = legacy.AmazonLogRewardModel(legacy.AmazonLogRewardConfig(reward_mode="item_centered"),
                                     item_mean_rating=torch.full((5,), 3.), global_mean_rating=3.)
    embeddings = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [-1., 0.]])
    h = SimilarityRewardModel(SimilarityRewardConfig(mode="embedding_cosine"), item_embeddings=embeddings)
    mix = MultiplicativeRewardModel([c, i, h])
    tokens = torch.arange(1, 5)[:, None]
    batch = dict(history_item_ids=torch.tensor([[0, 1, 1], [1, 2, 3]]),
                 history_mask=torch.tensor([[False, True, True], [True, True, True]]),
                 history_ratings=torch.tensor([[0., 3., 1.], [1., 2., 3.]]),
                 history_verified_purchase=torch.tensor([[False, False, True], [False, True, True]]),
                 target_item_ids=torch.tensor([2, 1]), target_ratings=torch.tensor([4., 5.]),
                 target_verified_purchase=torch.tensor([True, False]))
    v = h.item_embeddings[1:]
    cosine = ((v @ v.T + 1) / 2).clamp_min(h.cfg.reward_epsilon)
    base, count = catalog_base(batch, tokens, mix, cosine)
    candidates = torch.arange(1, 5).expand(2, 4)
    paths = trajectories(batch, candidates, tokens)
    torch.testing.assert_close(base, mix(batch, paths))
    multiplier = i(batch, paths)
    assert count > 0 and multiplier[0, 0] < 1 and multiplier[1, 0] > 1
    assert torch.equal(multiplier[:, -1], torch.ones(2))
    assert base[1, -1] == pytest.approx((c(batch, paths)[1, -1] * h.cfg.reward_epsilon).item())
