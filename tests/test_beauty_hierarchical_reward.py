import pytest
import torch

from scripts.beauty_conditional.hierarchical_reward import hierarchical_target
from scripts.beauty_conditional.train import EligibleTrie, dense_target, log_components


@pytest.mark.parametrize("omega", [0.0, .25, .5, .75, 1.0])
def test_sid_target_against_explicit_groups(omega):
    # Noncontiguous token IDs, interleaved rows, blocked and singleton groups.
    tokens = torch.tensor([[7, 1], [3, 5], [7, 8], [9, 4], [3, 1], [7, 2]])
    trie = EligibleTrie(tokens, "cpu")
    history = torch.tensor([[2, 5, 0], [1, 4, 0], [6, 3, 0]])
    scores = torch.tensor([[2., -1., .1, -30., 0., -3.], [-1., 1., 0., -1., 2., 3.],
                           [-30., 0., 1., .5, -1., 2.]])
    novelty = torch.tensor([.1, .2, .5, 0., .9, .8])
    w = torch.full((len(scores),), omega)
    target = hierarchical_target(trie, history, w, *log_components(scores, novelty[None]))
    expected = torch.zeros_like(target)
    for row, seen in enumerate(history):
        eligible = ~torch.isin(torch.arange(1, 7), seen)
        s = scores[row].double().sigmoid().clamp_min(1e-6)
        v = novelty.double().clamp_min(1e-6)
        for token in tokens[:, 0].unique():
            idx = eligible & (tokens[:, 0] == token)
            if idx.any():
                mass = s[idx].pow(8).sum() / s[eligible].pow(8).sum()
                weights = (s[idx] ** omega * v[idx] ** (1 - omega)) ** 8
                expected[row, idx] = mass * weights / weights.sum()
    torch.testing.assert_close(target, expected, rtol=1e-12, atol=0)
    torch.testing.assert_close(target.sum(1), torch.ones(3, dtype=torch.float64))
    if omega == 1:
        torch.testing.assert_close(target, dense_target(scores, novelty, history, w, "F1"),
                                   rtol=1e-12, atol=0)


def test_preference_only_moves_mass_within_the_first_prefix():
    trie = EligibleTrie(torch.tensor([[1, 2], [1, 3], [2, 2], [2, 3]]), "cpu")
    scores = torch.tensor([[2., -2., 0., 1.]]).expand(3, -1)
    novelty = torch.tensor([[.1, .9, .4, .5]])
    history = torch.zeros((3, 1), dtype=torch.long)
    q = hierarchical_target(trie, history, torch.tensor([0., .5, 1.]), *log_components(scores, novelty))
    mass = q[:, :2].sum(1)
    torch.testing.assert_close(mass, mass[0].expand(3), rtol=1e-12, atol=0)
    assert q[0, 0] < q[1, 0] < q[2, 0]
