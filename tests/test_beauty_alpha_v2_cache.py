import numpy as np
import torch

from scripts.beauty_conditional.alpha_v2_cache import eligible_rewards, choose_negative


def test_v2_masks_distinct_history_keeps_positive_in_z_and_ranks_other_items():
    base = torch.tensor([[10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]])
    novelty = torch.tensor([1.0, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    history = torch.tensor([[1, 1, 0]])
    positives = torch.tensor([3])
    z, top = eligible_rewards(base, novelty, history, positives)
    for k, alpha in enumerate([0, 1, 2, 4, 8]):
        mass = base[0].double() ** 4 * novelty.double() ** alpha
        mass[0] = 0
        torch.testing.assert_close(z[0, k], mass.sum().log())
        mass[2] = 0
        assert top[0, k].tolist() == (torch.argsort(mass, descending=True)[:5] + 1).tolist()
    assert choose_negative(top[:, 0], torch.tensor([[2, 4, 5]])).item() == 6


def test_lookup_uses_power_four_zero_seen_mass_and_dynamic_best(tmp_path):
    import json
    from scripts.beauty_conditional.alpha_v2_cache import ALPHAS, V2AlphaCache

    base = torch.arange(1, 21, dtype=torch.float32).reshape(2, 10)
    novelty = torch.linspace(0.1, 1, 10)
    history = torch.tensor([[10, 0], [1, 1]])
    positives = torch.tensor([2, 9])
    z, top = eligible_rewards(base, novelty, history, positives)
    for name, value in (
        ("base_reward", base),
        ("novelty", novelty),
        ("log_z", z),
        ("best_negatives", top),
        ("history", history),
    ):
        np.save(tmp_path / f"{name}.npy", value)
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(schema=2, base_power=4, alphas=ALPHAS, train_examples=2, catalog_items=10))
    )
    cache = V2AlphaCache(tmp_path)
    rows = torch.tensor([1, 0])
    alpha = torch.tensor([2.0, 4.0])
    ids = torch.tensor([[1, 5], [10, 2]])
    log_r, log_z = cache.lookup(rows, ids, alpha)
    assert log_r[:, 0].isneginf().all()
    expected = 4 * base[rows, ids[:, 1] - 1].double().log() + alpha * novelty[ids[:, 1] - 1].double().log()
    torch.testing.assert_close(log_r[:, 1], expected)
    torch.testing.assert_close(log_z, z[rows, [2, 3]])
    nominees = top[rows, [2, 3]]
    torch.testing.assert_close(cache.best_negative(rows, alpha, nominees[:, :4]), nominees[:, 4])
