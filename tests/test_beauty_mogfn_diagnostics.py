"""Small deterministic references for the optional offline diagnostics."""

import numpy as np
import pytest
import torch

from scripts.beauty_conditional.diagnostics.film import prebeam, sample_without_replacement
from scripts.beauty_conditional.diagnostics.gradients import gradient_alignment, linear_response
from scripts.beauty_conditional.diagnostics.sid_ranking import rerank
from scripts.beauty_conditional.diagnostics.sparse import sparsemax, tsallis_items, match_entropy
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.train import EligibleTrie
from test_beauty_conditional_evaluation import tiny_tiger


@pytest.mark.parametrize("injection", ["decoder_film", "output_film"])
def test_prebeam_matches_native(injection):
    inp, base, batch = tiny_tiger()
    model = RTConditionalTiger(base, injection=injection).eval()
    torch.nn.init.normal_(model.conditioner[-1].weight, std=0.05)
    rows = list(prebeam(model, inp.tokens, batch, [0.0, 1.0], check=True))
    assert not torch.equal(rows[0][3], rows[1][3])
    for _, train, valid, raw in rows:
        assert torch.isneginf(train[0, 0]) and torch.isneginf(train[1, [1, 3]]).all()
        assert torch.isfinite(valid).all() and (raw.exp().sum(1) < 1.0).all()
        items = sample_without_replacement(train, 1.0, k=118, generator=torch.Generator().manual_seed(7))
        assert all(len(set(row)) == 118 for row in items.tolist())
        assert 1 not in items[0] and 2 not in items[1] and 4 not in items[1]
        with pytest.raises(ValueError):
            sample_without_replacement(train, 1.0, k=119)


def test_paired_temperatures():
    x = torch.tensor([[2.0, 1.0, -torch.inf]])
    g = torch.tensor([[0.0, 1.0, 100.0]])
    assert sample_without_replacement(x, 0.1, 2, noise=g).tolist() == [[1, 2]]
    assert sample_without_replacement(x, 2.0, 2, noise=g).tolist() == [[2, 1]]


def test_gradients_and_linear_response(monkeypatch):
    inp, base, batch = tiny_tiger()
    model = RTConditionalTiger(base).eval()
    p = model.conditioner[-1].weight.sum()
    q = model.base.model.shared.weight.sum()
    a = gradient_alignment(model, q + p.detach(), p - q, 0.5)
    assert a["last"]["sft"] == 0 and a["last"]["weighted_aux"] > 0
    assert a["base"]["cosine"] == pytest.approx(-1)
    assert all(v.grad is None for v in model.parameters())
    from scripts.beauty_conditional import classic_full

    inp.teacher = None
    monkeypatch.setattr(classic_full, "teacher_scores", lambda *_: torch.randn(2, len(inp.tokens)))
    result = linear_response(model, inp, EligibleTrie(inp.tokens, "cpu"), [batch], "cpu")
    assert result["root_tv"] == 0 and result["teacher_tv"] > 0


def test_matched_reranking():
    out = rerank(
        [[[2, 1, 5], [1, 2, 5]]],
        [[0.0, 1.0, 3.0, 5.0, 8.0, 0.0]],
        [[4, 0]],
        [0, 2, 2, 2, 2, 2],
        [0, 1, 1, 1, 1, 0],
    )
    np.testing.assert_array_equal(out, [[[3, 2, 5], [3, 2, 5]]])


def test_sparse_teachers():
    np.testing.assert_allclose(sparsemax([[0.0, 0.5, -np.inf]]), [[0.25, 0.75, 0.0]])
    assert match_entropy([[0.0, 0.5, -np.inf]])["exp"] > 0
    sid = [[2, 1], [1, 1], [1, 2], [2, 2]]
    np.testing.assert_allclose(tsallis_items([0, 0, 0, 0], [1, 1, 1, 0], sid), [1 / 3, 1 / 3, 1 / 3, 0])
    np.testing.assert_allclose(tsallis_items([10, 0, 0, 0], [1, 1, 1, 0], sid), [1, 0, 0, 0])
