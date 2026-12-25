import pandas as pd
import pytest
import torch

from scripts.beauty_conditional.alpha_model import AlphaConditionalTiger, evaluate_alpha_grid
from scripts.beauty_conditional.evaluate import SIDTrie
from test_beauty_conditional_evaluation import tiny_tiger


def test_alpha_sft_and_candidate_scores_use_same_row_condition():
    inputs, baseline, batch = tiny_tiger()
    baseline.requires_grad_(False)
    model = AlphaConditionalTiger(baseline).eval()
    ids = inputs.tokens[batch["target_item_ids"] - 1]
    batch.update(target_token_ids=ids, target_token_mask=torch.ones_like(ids, dtype=torch.bool))
    candidates = ids.unsqueeze(0).expand(2, -1, -1)
    batch["alpha"] = torch.tensor([0.0, 8.0])
    assert torch.equal(model(batch).logits, baseline(batch).logits)
    assert torch.equal(
        model.candidate_log_probs(batch, candidate_token_ids=candidates),
        baseline.score_items_valid_actions(batch, candidate_token_ids=candidates),
    )
    assert all(p.requires_grad for p in model.base.parameters())
    assert all(p.grad is None for p in baseline.parameters())
    logits = model(batch).logits
    torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids).backward()
    for p in (model.model.shared.weight, model.conditioner[-1].weight):
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    assert model.model.shared.weight.data_ptr() != baseline.model.shared.weight.data_ptr()
    mixed = model.candidate_token_logits(batch, candidate_token_ids=candidates)
    torch.testing.assert_close(model(batch).logits, mixed[torch.arange(2), torch.arange(2)])
    actual = model.candidate_log_probs(batch, candidate_token_ids=candidates)
    for row, alpha in enumerate((0.0, 8.0)):
        fixed = model.candidate_token_logits(dict(batch, alpha=alpha), candidate_token_ids=candidates)
        torch.testing.assert_close(mixed[row], fixed[row])
        assert not torch.allclose(mixed[1 - row], fixed[1 - row])
        expected = model.candidate_log_probs(dict(batch, alpha=alpha), candidate_token_ids=candidates)
        torch.testing.assert_close(actual[row], expected[row])
    model.zero_grad()
    actual.mean().backward()
    for p in (model.model.shared.weight, model.conditioner[-1].weight):
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0
    for invalid in (-0.1, 8.1, float("nan"), torch.ones(3), torch.ones(2, 1)):
        with pytest.raises(ValueError, match="alpha"):
            model(dict(batch, alpha=invalid))


def test_alpha_condition_reaches_packed_beam_and_sample_grid(tmp_path):
    inputs, baseline, batch = tiny_tiger()
    model = AlphaConditionalTiger(baseline).eval()
    with torch.no_grad():
        model.conditioner[-1].weight.normal_(std=0.5)
    trie = SIDTrie(inputs.tokens, "cpu")
    batch["alpha"] = torch.tensor([2., 8.])
    items, scores = model.decode(batch, trie, decoder="beam", k=100)
    sids = inputs.tokens[items - 1]
    logits = model.candidate_token_logits(batch, candidate_token_ids=sids)
    from scripts.beauty_conditional.train import EligibleTrie, unique_history
    expected = EligibleTrie(inputs.tokens, "cpu").transitions(
        logits, items, unique_history(batch)
    )[0].sum(-1)
    torch.testing.assert_close(scores, expected)
    rows = evaluate_alpha_grid(inputs, model, [batch], run="conditional", split="val", checkpoint="toy",
                               output_dir=tmp_path, alphas=(2., 8.), seed=31)
    assert len(rows) == 4
    for row in rows:
        recs = pd.read_parquet(row["directory"] + "/recommendations.parquet")
        with torch.inference_mode():
            ids, _ = model.decode(dict(batch, alpha=torch.full((2,), row["alpha"])), trie,
                                  decoder=row["decoder"], generator=torch.Generator().manual_seed(31))
        assert torch.equal(ids, torch.tensor(recs.item_id.to_numpy().reshape(2, 10)))
