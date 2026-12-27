"""Cross-check exact sequential target masses, sparse auxiliary losses."""
import numpy as np
import pytest
import torch

from scripts.beauty_conditional import sequential_front as seq
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.train import unique_history
from test_beauty_conditional_training import setup_toy


def test_integral_matches_brute_ray_breakpoints_and_ties():
    # Include ties in either coordinate, identical points, and right padding.
    rng = np.random.default_rng(42)
    a = rng.integers(1, 9, (32, 2)) / 8.
    ss, vv = a[np.lexsort((-a[:, 1], -a[:, 0]))].T
    s, v = (torch.tensor(np.pad(row, (0, 3)))[None] for row in (ss, vv))
    q0, q1 = seq.integral(s, v)
    cuts = np.unique(np.r_[0., 1., (np.arctan2(vv[:, None], ss) * (2/np.pi)).ravel()])
    expected = np.zeros((2, len(ss) + 3))
    weights = 1. / np.log2(np.arange(2, 12))
    weights /= weights.sum()
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        theta = (lo + hi) * np.pi/4
        score = np.minimum(ss / np.cos(theta), vv / np.sin(theta))
        top = np.argsort(-score, kind="stable")[:10]
        expected[0, top] += weights * (hi**2 - lo**2)
        expected[1, top] += weights * (2*(hi-lo) - hi**2 + lo**2)
    np.testing.assert_allclose(torch.cat([q0, q1]).numpy(), expected, atol=1e-14)
    for w, key in [(0., vv), (1., ss)]:
        actual = seq.direct(s, v, torch.tensor([w]))[0]
        top = np.argsort(-key, kind="stable")[:10]
        np.testing.assert_allclose(actual[top].numpy(), weights)
        assert actual.count_nonzero() == 10


@pytest.mark.parametrize("method", ["db", "prefix_ce", "tb", "subtb"])
def test_sparse_loss_allows_zero_purchase_and_keeps_repeated_paths(method):
    model, inputs, trie, batch = setup_toy()
    model = RTConditionalTiger(model.base, injection="output_concat", encoding="raw").eval()
    batch["omega"] = torch.tensor([0., 1.])
    history = unique_history(batch)
    q = torch.zeros(2, len(inputs.tokens), dtype=torch.double)
    q[:, -1] = 1.
    assert (seq.draw(q) == 16).all()
    sft, aux = seq.losses(model, trie, batch, history, q, check=True, method=method)
    assert sft > 0 and aux > 0
    (sft + aux).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_db_matches_edge_log_ratios_with_zero_flow_siblings(monkeypatch):
    base, _, trie, batch = setup_toy()
    model = RTConditionalTiger(base.base, injection="output_concat", encoding="raw").eval()
    batch["omega"] = torch.tensor([.25, .75])
    q = torch.zeros(2, 16, dtype=torch.double)
    q[:, [8, 12, 13]] = torch.tensor([.25, .5, .25], dtype=q.dtype)
    items = torch.tensor([[13, 13, 9], [9, 14, 14]])
    monkeypatch.setattr(seq, "draw", lambda q: items)
    sft, db = seq.losses(model, trie, batch, unique_history(batch), q, check=True, method="db")
    # All four root branches and all leaves below branches 3 and 4 are legal.
    # Items 13 and 14 share root branch 4 with total mass .75.
    paths = trie.tokens[items]
    logits = model.candidate_token_logits(batch, candidate_token_ids=paths)
    root = logits[:, :, 0, 1:5].log_softmax(-1).gather(-1, paths[:, :, :1] - 1).squeeze(-1)
    leaf = logits[:, :, 1, 5:9].log_softmax(-1).gather(-1, paths[:, :, 1:] - 5).squeeze(-1)
    p = torch.where(items == 9, .25, .75).double()
    expected = ((root - p.log()).square() + (leaf - (q.gather(1, items-1) / p).log()).square()).mean() / 2
    torch.testing.assert_close(db, expected)
    prefix_sft, _ = seq.losses(model, trie, batch, unique_history(batch), q, check=True)
    torch.testing.assert_close(sft, prefix_sft)


def test_pareto_band_respects_row_order_history_and_interpolation():
    _, inputs, _, batch = setup_toy()
    history = unique_history(batch)
    band = seq.build_band(inputs, [batch], 2, "cpu")
    idx = torch.tensor([1, 0])
    def mass(name, w):
        q = band.target(name, idx, torch.full((2,), w), len(inputs.tokens))
        assert torch.all(q >= 0)
        torch.testing.assert_close(q.sum(1), q.new_ones(2))
        assert not q.masked_select(torch.arange(1, 17).view(1, 1, -1).eq(history[idx, :, None]).any(1)).any()
        return q
    assert (mass("ray", .5).count_nonzero(1) == 10).all()
    torch.testing.assert_close(mass("integrated", .25), .75*mass("integrated", 0.) + .25*mass("integrated", 1.))
