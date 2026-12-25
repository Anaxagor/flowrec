"""Cross-check the same policy in training, validation and final test."""
from types import SimpleNamespace

import pytest
import torch

from scripts.beauty_conditional import classic_full
from scripts.beauty_conditional.evaluate import SIDTrie, _logits
from scripts.beauty_conditional.pareto_test import classic_selector, restore
from scripts.beauty_conditional.rt_model import (
    ENCODINGS, INJECTIONS, RTConditionalTiger, preference_features,
)
from scripts.beauty_conditional.train import EligibleTrie
from test_beauty_conditional_evaluation import tiny_tiger


def test_hv_controls_selection_and_patience():
    history = [dict(epoch=i, ndcg5=i/100, beam_hv=.01, beam_tail_ndcg=.1) for i in range(1, 16)]
    assert not classic_full.stopping(history[:-1], .01)
    assert classic_full.stopping(history, .01)
    history[11]["beam_hv"] = .011
    assert not classic_full.stopping(history, .01)
    assert classic_full.stopping(history, .012)
    assert classic_full.select_epoch(history)["epoch"] == 12
    history[12].update(beam_hv=.011, beam_tail_ndcg=.2)
    history[13].update(beam_hv=.011, beam_tail_ndcg=.2)
    assert classic_selector(dict(monitor="val/grid_hv", selection_rule="max_grid_hv_then_tail_then_earliest"))(history)["epoch"] == 13
    old = dict(monitor="val/mean_ndcg@5", selection_rule="max_mean_ndcg5_then_earliest")
    assert classic_selector(old)(history)["epoch"] == 15
    with pytest.raises(ValueError):
        classic_selector(dict(old, monitor="val/grid_hv"))


def test_preference_features():
    w = torch.tensor([0., .01, 1/32, .25, .5, .75, .99, 1.])
    torch.testing.assert_close(preference_features(w, "raw"), torch.stack((w, 1-w), 1))
    bits = preference_features(w, "thermometer")
    assert bits.sum(1).tolist() == [0, 0, 1, 4, 8, 12, 16, 16]
    assert (bits[:, :-1] >= bits[:, 1:]).all()
    assert (bits[1:] >= bits[:-1]).all()


def test_control_probe_direction_and_forced_prefix(monkeypatch):
    # At the root, q_0=(.8,.2), q_1=(.2,.8). The last token is forced.
    trie = EligibleTrie(torch.tensor([[1, 3], [2, 3]]), "cpu")
    inputs = SimpleNamespace(novelty=torch.tensor([0., .8, .2]), teacher=None)
    batch = dict(history_item_ids=torch.tensor([[0]]), history_mask=torch.tensor([[False]]),
                 target_item_ids=torch.tensor([1]))
    scores = torch.tensor([[.2, .8]]).logit()
    monkeypatch.setattr(classic_full, "teacher_scores", lambda teacher, batch: scores)

    def logits(batch, *, candidate_token_ids):
        z = torch.zeros(1, 1, 2, 4)
        z[0, 0, 0, 1:3] = scores[0] * (batch["omega"] - .5)
        return z

    student = SimpleNamespace(candidate_token_logits=logits)
    rows = classic_full.control_probe(student, inputs, trie, [batch], "cpu", 1.)
    assert [row["omega"] for row in rows] == [0., 1., .2, .8]
    for row in rows:
        assert row["gap_by_depth"] == pytest.approx([2 * row["gap"], 0.])
        assert row["gap"] > 0
    assert rows[0]["gap"] == pytest.approx(.3 * torch.log(torch.tensor(4.)).item())
    student.candidate_token_logits = lambda *a, **kw: torch.zeros(1, 1, 2, 4)
    assert all(r["gap"] == 0 for r in classic_full.control_probe(student, inputs, trie, [batch], "cpu", 1.))


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("injection", INJECTIONS)
def test_conditioning_paths(tmp_path, injection, encoding):
    inputs, base, batch = tiny_tiger()
    inputs.model = base
    arch = dict(injection=injection, encoding=encoding)
    model = RTConditionalTiger(base, **arch).eval()
    ids = inputs.tokens[batch["target_item_ids"] - 1]
    batch.update(omega=torch.tensor([.15, .9]), target_token_ids=ids,
                 target_token_mask=torch.ones_like(ids, dtype=torch.bool))
    candidates = inputs.tokens[torch.randint(len(inputs.tokens), (2, 20))]
    reference = base(batch).logits.detach()
    initial = model(batch).logits
    assert torch.equal(initial, model(dict(batch, omega=.5)).logits)
    if injection in ("decoder_additive", "output_concat", "decoder_film", "output_film", "hypernetwork"):
        assert torch.equal(initial, reference)
    else:
        assert not torch.equal(initial, reference)
        if injection == "decoder_token":
            torch.testing.assert_close(initial[:, 0], reference[:, 0])
    torch.nn.functional.cross_entropy(initial.transpose(1, 2), ids).backward()
    grad = model.conditioner[-1].weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    if injection.endswith("_film"):
        assert (grad.reshape(-1, 2, base.config.d_model, grad.shape[-1]).abs().sum((2, 3)) > 0).all()
    if injection == "hypernetwork":
        from scripts.beauty_conditional.rt_model import HYPER_RANK
        assert grad[HYPER_RANK * base.config.d_model:-initial.size(-1)].norm() > 0
    torch.optim.SGD(model.conditioning_parameters(), lr=.01).step()
    assert torch.equal(base(batch).logits, reference)
    left = model(dict(batch, omega=0.)).logits
    right = model(dict(batch, omega=1.)).logits
    assert not torch.allclose(left, right)
    if encoding == "thermometer":
        assert torch.equal(left, model(dict(batch, omega=.01)).logits)
    if injection == "output_concat":
        # At fixed histories, an affine head gives the same shift to every prefix.
        torch.testing.assert_close(right-left, (right-left)[0, 0].expand_as(left))
    if injection == "encoder_token":
        with pytest.raises(ValueError, match="fresh history"):
            model.candidate_token_logits(base.cache_history_encoding(batch), candidate_token_ids=candidates)

    # Per-history preferences must follow the correct candidates and beam groups.
    teacher = model.candidate_token_logits(model.encoded_batch(batch), candidate_token_ids=candidates)
    for i, omega in enumerate(batch["omega"]):
        single = model.candidate_token_logits(dict(batch, omega=omega), candidate_token_ids=candidates)
        torch.testing.assert_close(single[i], teacher[i])
    gold = model.candidate_token_logits(batch, candidate_token_ids=ids[:, None])
    torch.testing.assert_close(gold[:, 0], model(batch).logits)
    with model.decoder_condition(batch["omega"]):
        encoded = model._history_encoder_outputs(batch)
        for width in (1, 10, 20):
            prefix = ids.new_full((2, width, 1), model.decoder_start_token_id)
            for depth in range(ids.size(-1)):
                torch.testing.assert_close(_logits(model, encoded, prefix), teacher[:, :width, depth])
                prefix = torch.cat((prefix, candidates[:, :width, depth:depth+1]), dim=2)

    trie = SIDTrie(inputs.tokens, "cpu")
    top, scores = model.decode(batch, trie, decoder="beam")
    selected = inputs.tokens[top-1]
    logits = model.candidate_token_logits(batch, candidate_token_ids=selected)
    from scripts.beauty_conditional.train import EligibleTrie, unique_history
    expected = EligibleTrie(inputs.tokens, "cpu").transitions(
        logits, top, unique_history(batch)
    )[0].sum(-1)
    torch.testing.assert_close(scores, expected)
    checkpoint = tmp_path / "best.pt"
    meta = dict(architecture=arch)
    torch.save(dict(meta=meta, epoch=1, lambda_aux=.7, model=model.state_dict()), checkpoint)
    info = dict(best_epoch=1, lambda_aux=.7, heads=None, selection_grid=[0., 1.])
    restored = restore(inputs, checkpoint, meta, info, "cpu")
    assert torch.equal(restored(batch).logits, model(batch).logits)
    actual = restored.generate(batch, num_beams=10, num_return_sequences=10, exclude_seen_items=True)
    assert torch.equal(selected, actual)
    shared = dict(batch, omega=.25)
    expected_top, _ = restored.decode(shared, trie, decoder="beam")
    generated = restored.generate(shared, num_beams=10, num_return_sequences=10, exclude_seen_items=True)
    assert torch.equal(inputs.tokens[expected_top-1], generated)
