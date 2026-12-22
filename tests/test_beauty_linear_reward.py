import torch
from scripts.beauty_conditional.linear_reward import linear_target
from scripts.beauty_conditional.train import dense_target


def test_linear_reward_is_before_power_and_normalization():
    scores = torch.tensor([[-2., 1., -4., 3., -20.]]).expand(5, -1)
    novelty = torch.tensor([.1, .7, .8, 0., 1.])
    history = torch.tensor([[0, 2]]).expand(5, -1)
    weights = torch.linspace(0, 1, 5)
    y = linear_target(scores, novelty, history, weights)
    w = weights.double()[:, None]
    r = (w*scores.double().sigmoid().clamp_min(1e-6) + (1-w)*novelty.double().clamp_min(1e-6))**8
    r[:, 1] = 0
    torch.testing.assert_close(y, r/r.sum(-1, keepdim=True), rtol=1e-12, atol=1e-15)
    assert (y[:, 1] == 0).all() and (y[:, [0,2,3,4]] > 0).all()
    g = dense_target(scores, novelty, history, weights, 'F1')
    torch.testing.assert_close(g[[0,4]], y[[0,4]], rtol=1e-12, atol=1e-15)
    assert not torch.allclose(g[2], y[2])


def test_curriculum_linear_pair():
    from scripts.beauty_conditional.classic_full import LINEAR_CELLS, curriculum_target
    assert LINEAR_CELLS == [("linear", "db"), ("linear", "prefix_ce")]
    args = (torch.tensor([[2., -2., 0.]]), torch.tensor([.1, .6, .7]),
            torch.tensor([[3]]), torch.tensor([.5]))
    torch.testing.assert_close(curriculum_target(*args, "linear", 8), linear_target(*args))
    torch.testing.assert_close(curriculum_target(*args, "F1", 8), dense_target(*args, "F1"))
