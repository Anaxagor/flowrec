import math

import pandas as pd
import pytest
import torch

from scripts.beauty_conditional.alpha_v2_model import AlphaV2Tiger, EVAL_ALPHAS, evaluate_alpha_v2_grid
from scripts.beauty_conditional.evaluate import decode
from scripts.beauty_conditional.rt_model import _active_condition
from test_beauty_conditional_evaluation import tiny_tiger


def test_v2_gate_and_optimizer_update_backbone_and_conditioner():
    inputs, baseline, batch = tiny_tiger()
    model = AlphaV2Tiger(baseline, inputs.tokens).eval()
    ids = inputs.tokens[batch["target_item_ids"] - 1]
    batch.update(alpha=torch.tensor([0., 3.]), target_token_ids=ids, target_token_mask=torch.ones_like(ids).bool())
    reference = baseline(batch).logits.detach()
    assert torch.equal(model(batch).logits, reference)
    groups = model.optimizer_groups()
    opt = torch.optim.AdamW(groups)
    assert [g["lr"] for g in opt.param_groups] == [3e-5, 3e-4]
    assert set(id(p) for g in opt.param_groups for p in g["params"]) == {id(p) for p in model.parameters()}
    logits = model(batch).logits
    zero_grad = torch.autograd.grad(logits[0].sum(), model.conditioner[-1].weight, retain_graph=True)[0]
    assert torch.count_nonzero(zero_grad) == 0
    torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids).backward()
    assert model.conditioner[-1].weight.grad.norm() > 0 and model.model.shared.weight.grad.norm() > 0
    opt.step()
    with model.decoder_condition(batch["alpha"]):
        bias = _active_condition.get()[1]
        expect = torch.tensor([math.log1p(3) / math.log(9)])
        features = torch.stack((expect, 1-expect), dim=1)
        torch.testing.assert_close(bias[1].flatten(), model.conditioner(features).flatten() * 3 / 8)
        assert torch.count_nonzero(bias[0]) == 0
    assert not torch.equal(model(batch).logits[0], reference[0])
    for invalid in (-0.1, 8.1, float("nan"), torch.ones(3), torch.ones(2, 1)):
        with pytest.raises(ValueError, match="alpha"):
            model(dict(batch, alpha=invalid))


def test_v2_likelihood_beam_and_sample_share_eligible_policy(tmp_path):
    inputs, baseline, batch = tiny_tiger()
    model = AlphaV2Tiger(baseline, inputs.tokens).eval()
    with torch.no_grad():
        model.conditioner[-1].weight.normal_(std=0.3)
    batch["alpha"] = torch.tensor([0.5, 3.])
    encoded = model.encoded_batch(batch)
    catalog = torch.arange(1, 121)
    with torch.no_grad():
        full = []
        for row in range(2):
            # Score every eligible item with its history and fixed scalar alpha.
            one = {k: v[row:row+1] for k, v in encoded.items()}
            keep = ~torch.isin(catalog, one["history_item_ids"][one["history_mask"]])
            lp = model.eligible_log_probs(one, catalog[keep][None, :])
            torch.testing.assert_close(lp.exp().sum(), torch.tensor(1.))
            full.append(dict(zip(catalog[keep].tolist(), lp[0].tolist())))
        items, scores = model.decode(batch, decoder="beam", k=100)
        mixed = model.eligible_log_probs(encoded, items)
        torch.testing.assert_close(mixed, scores)
        for i in range(2):
            torch.testing.assert_close(mixed[i], torch.tensor([full[i][key] for key in items[i].tolist()]))
        assert torch.equal(model.generate(batch, num_beams=100, num_return_sequences=5),
                           inputs.tokens[items[:, :5] - 1])
        with pytest.raises(ValueError, match="eligible"):
            model.eligible_log_probs(encoded, torch.tensor([[1], [4]]))
        # Under zero gating the sampled trace matches the original frozen eligible decoder.
        ref, _ = decode(baseline, batch, model.trie, decoder="sample", k=10,
                        generator=torch.Generator().manual_seed(7), normalized=True)
        sampled, _ = model.decode(dict(batch, alpha=0), decoder="sample", k=10,
                                  generator=torch.Generator().manual_seed(7))
        assert torch.equal(ref, sampled)
    rows = evaluate_alpha_v2_grid(inputs, model, [batch], run="v2", split="val", checkpoint="toy",
                                  output_dir=tmp_path, seed=18)
    assert EVAL_ALPHAS == (0, 0.5, 1, 2, 3, 4, 8)
    assert {r["alpha"] for r in rows} == set(EVAL_ALPHAS)
    assert len(rows) == 2 * len(EVAL_ALPHAS)
    for row in rows:
        assert row["token_normalization"] == "eligible_children"
        recs = pd.read_parquet(row["directory"] + "/recommendations.parquet")
        expected, _ = model.decode(dict(batch, alpha=row["alpha"]), decoder=row["decoder"],
                                   generator=torch.Generator().manual_seed(18))
        assert torch.equal(expected, torch.tensor(recs.item_id.to_numpy().reshape(2, 10)))
