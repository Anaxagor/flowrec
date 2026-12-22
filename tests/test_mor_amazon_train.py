import json
from types import SimpleNamespace

import pytest
import torch

from scripts.beauty_conditional.train import EligibleTrie
from scripts.beauty_conditional.rt22_losses import log_mixture
from scripts.mor_amazon import train
from scripts.mor_amazon.models import make_student
from test_beauty_conditional_evaluation import tiny_tiger


def test_physical_epoch_sizes_and_shuffle():
    for n, remainder in ((131413, 341), (116989, 253)):
        batches = train.epoch_rows(n, 42, 1)
        assert all(len(batch) == 1024 for batch in batches[:-1])
        assert len(batches[-1]) == remainder
        order = torch.cat(batches)
        assert torch.equal(order.sort().values, torch.arange(n))
        assert torch.equal(train.epoch_rows(n, 42, 1)[0], batches[0])
        assert not torch.equal(train.epoch_rows(n, 42, 2)[0], batches[0])


def test_balance_density_duplicate_atoms_and_blocked_instruments_gold():
    trie = EligibleTrie(torch.arange(1, 7).reshape(6, 1), "cpu")
    history = torch.tensor([[1], [1]])
    draws = torch.tensor([[2, 3, 5, 6], [2, 3, 5, 6]])
    top, gold = torch.tensor([2, 2]), torch.tensor([2, 1])
    with pytest.raises(ValueError, match="gold"):
        train.stratified_group(trie, history, draws, top, top, gold)
    items, mass = train.stratified_group(trie, history, draws, top, top, gold, allow_blocked_gold=True)
    assert (items != 1).all()
    # pi=uniform eligible here. Three Dirac atoms coincide in the first row.
    expected = torch.tensor([[0., 0., 3., 0., 0., 0., 0.],
                             [0., 0., 2., 0., 0., 0., 0.]], dtype=torch.double)
    uniform_slots = torch.tensor([[1.], [2.]], dtype=torch.double)
    expected = (expected.gather(1, items) + (4 + uniform_slots) / 5) / 8
    lp = torch.full((2, 8), 0.2, dtype=torch.double).log()
    torch.testing.assert_close(log_mixture(lp, 4, mass).exp(), expected)


def test_soft_grpo_fixed_point_snis_stopgrad_and_interpolation():
    lp = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    omega = torch.tensor([0., .5, 1.])
    log_u = (lp.detach() + 1).requires_grad_()
    # Adding a constant to all rewards must leave the entropy-matched group advantage zero.
    loss, _, _ = train.objective(lp, lp, omega, "M3b_soft_grpo")
    assert loss.item() == 0.
    weights = torch.full_like(lp, .3, requires_grad=True)
    loss, _, sampled_weights = train.objective(lp, log_u, omega, "M4_snis_ce", weights)
    loss.backward()
    torch.testing.assert_close(lp.grad, -sampled_weights / 3)
    assert weights.grad is None and log_u.grad is None
    a = {"weight": torch.tensor([0., 1.]), "sid": torch.tensor([7])}
    b = {"weight": torch.tensor([8., 3.]), "sid": torch.tensor([7])}
    middle = train.interpolate(a, b, .25, {"weight"})
    torch.testing.assert_close(middle["weight"], torch.tensor([2., 1.5]))
    with pytest.raises(ValueError, match="buffers"):
        train.interpolate(a, dict(b, sid=torch.tensor([8])), .25, {"weight"})


def test_early_stopping_and_global_tie_band():
    history = [dict(epoch=i + 1, beam_hv=hv, beam_tail_ndcg=tail) for i, (hv, tail) in
               enumerate(((.30, .9), (.30008, .5), (.30011, .01)))]
    assert train.select_epoch(history)["epoch"] == 2
    flat = [dict(epoch=i + 1, beam_hv=.3, beam_tail_ndcg=.1) for i in range(8)]
    assert not train.stopping(flat[:7]) and train.stopping(flat)
    flat[6]["beam_hv"] += .000051
    assert not train.stopping(flat)
    assert train.stopping(flat + flat[:3])


@pytest.mark.parametrize("method", ("M1_vargrad_self", "M3a_grpo", "M3b_soft_grpo", "M4_snis_ce"))
def test_tiger_training_backprop_without_teacher(method):
    inputs, ref, batch = tiny_tiger()
    ref.requires_grad_(False)
    model = make_student(ref)
    trie = EligibleTrie(inputs.tokens, "cpu")
    anchors = {key: batch["target_item_ids"] for key in ("sft_top", "sft_joint_top")}
    loss, stats = train.step_loss(model, ref, inputs, trie, batch, torch.tensor([0., 1.]), method, anchors)
    loss.backward()
    assert torch.isfinite(loss) and model.base.model.shared.weight.grad is not None
    assert model.model.lm_head.up.weight.grad is not None and not any(p.grad is not None for p in ref.parameters())
    assert all(stats[k] is not None for k in ("raw_var_w0", "raw_var_w1"))
    assert (stats["ess"] is not None) == (method == "M4_snis_ce")


def test_interrupted_epoch_validation_resumes_exact_optimizer_and_rng(monkeypatch, tmp_path):
    inputs, ref, batch = tiny_tiger()
    inputs.model = ref
    inputs.dm = SimpleNamespace()
    monkeypatch.setattr(train, "BATCH", 2)
    monkeypatch.setattr(train, "MAX_EPOCHS", 2)

    def collate(rows):
        return dict({k: v[torch.tensor(rows) % 2] for k, v in batch.items()}, example_indices=torch.tensor(rows))

    monkeypatch.setattr(train, "create_indexed_parts", lambda dm, sub: (range(3), collate))
    interrupt_at = None
    validations = 0

    def fake_validation(inputs, model, trie, omegas):
        nonlocal validations
        validations += 1
        torch.rand(33)  # Like torch DataLoader's worker seed, this must not affect future proposals.
        if interrupt_at == validations:
            raise RuntimeError("interrupted during validation")
        return [dict(ndcg=.3, novelty=.5, tail_ndcg=.1, omega=w) for w in omegas]

    monkeypatch.setattr(train, "_epoch_grid", fake_validation)
    monkeypatch.setattr(train, "_eval", lambda *args: [])
    anchors = {k: torch.tensor([10, 120, 10]) for k in ("sft_top", "sft_joint_top")}

    def launch(dest):
        dest.mkdir(exist_ok=True)
        return train._train(inputs, "beauty", "tiger", "M1_vargrad_self", 42, torch.device("cpu"),
                            dest, {}, anchors)

    refdir, resumed = tmp_path / "direct", tmp_path / "interrupted"
    launch(refdir)
    interrupt_at = validations + 1
    with pytest.raises(RuntimeError, match="interrupted during validation"):
        launch(resumed)
    assert launch(resumed)["steps"] == 4
    a, b = [torch.load(root / "last.pt", weights_only=True) for root in (refdir, resumed)]
    assert a["progress"]["records"] == b["progress"]["records"]
    assert torch.equal(a["rng"]["cpu"], b["rng"]["cpu"])
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k])
    assert json.loads((resumed / "complete.json").read_text())["best_epoch"] == 1


def test_metrics_only_epoch_matches_exported_validation(tmp_path):
    from scripts.mor_amazon.evaluation import evaluate_grid

    inputs, ref, batch = tiny_tiger()
    inputs.manifest_sha256 = "synthetic-validation-fixture"
    # One held-out target repeats an observed item and stays in the LOO denominator.
    batch["target_item_ids"][0] = 1

    class Loader(list):
        dataset = (0, 1)

    loader = Loader([batch])
    inputs.dm.val_dataloader = lambda: loader
    model = make_student(ref)
    trie = EligibleTrie(inputs.tokens, "cpu")
    values = (0., .5, 1.)
    monitor = train._epoch_grid(inputs, model, trie, values)
    selected = evaluate_grid(inputs, model, loader, dataset="instruments", backbone="tiger",
                             run="M1_vargrad_self", split="validation", checkpoint="toy",
                             output_dir=tmp_path, omegas=values, decoders=("beam",))
    for fast, exported in zip(monitor, selected):
        for key in ("ndcg", "novelty", "tail_ndcg"):
            assert fast[key] == pytest.approx(exported[key], abs=1e-12)
        assert fast["users"] == exported["users"] == 2
