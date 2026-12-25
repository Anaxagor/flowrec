import pandas as pd
import pytest
import torch

from scripts.beauty_conditional.evaluate import SIDTrie, _logits, decode
from scripts.beauty_conditional.rt_model import RTConditionalTiger, evaluate_grid
from test_beauty_conditional_evaluation import tiny_tiger


def test_neutral_condition_gradient_and_nested_scopes():
    inputs, frozen, batch = tiny_tiger()
    frozen.requires_grad_(False)
    model = RTConditionalTiger(frozen).eval()
    omega = torch.tensor([0.0, 1.0])
    batch = dict(batch, omega=omega)
    ids = inputs.tokens[batch["target_item_ids"] - 1]
    batch.update(target_token_ids=ids, target_token_mask=torch.ones_like(ids, dtype=torch.bool))
    candidates = ids[:, None, :]
    reference = frozen.candidate_token_logits(batch, candidate_token_ids=candidates)
    assert torch.equal(model(batch).logits, frozen(batch).logits)
    assert torch.equal(
        model.candidate_token_logits(batch, candidate_token_ids=candidates), reference
    )
    trie = SIDTrie(inputs.tokens, "cpu")
    assert torch.equal(
        model.decode(batch, trie, decoder="beam")[0], decode(frozen, batch, trie, decoder="beam")[0]
    )
    assert torch.equal(
        model.generate(batch, num_beams=10, num_return_sequences=10, exclude_seen_items=True),
        frozen.generate(batch, num_beams=10, num_return_sequences=10, exclude_seen_items=True),
    )
    assert next(frozen.parameters()).data_ptr() != next(model.base.parameters()).data_ptr()
    assert all(p.requires_grad for p in model.base.parameters()) and not any(
        p.requires_grad for p in frozen.parameters()
    )

    model.zero_grad()
    cached = model.encoded_batch(batch)
    logits = model.candidate_token_logits(cached, candidate_token_ids=candidates)
    loss = torch.nn.functional.cross_entropy(logits[:, 0].transpose(1, 2), ids)
    loss.backward()
    grad = model.conditioner[-1].weight.grad
    assert torch.isfinite(grad).all() and (grad.flatten(1).norm(dim=1).sum() > 0)
    torch.optim.SGD(model.conditioning_parameters(), lr=1).step()
    assert torch.equal(
        frozen.candidate_token_logits(batch, candidate_token_ids=candidates), reference
    )
    with model.decoder_condition(omega):
        mixed = model.base.candidate_token_logits(cached, candidate_token_ids=candidates)
        with pytest.raises(ValueError):
            with model.decoder_condition(1 - omega):
                swapped = model.base.candidate_token_logits(cached, candidate_token_ids=candidates)
                raise ValueError("unwind")
        restored = model.base.candidate_token_logits(cached, candidate_token_ids=candidates)
    assert torch.equal(mixed, restored) and not torch.equal(mixed, swapped)
    with pytest.raises(RuntimeError, match="scope"):
        model.base.candidate_token_logits(cached, candidate_token_ids=candidates)
    with pytest.raises(ValueError, match="per history"):
        model.candidate_token_logits(
            dict(batch, omega=torch.zeros(3)), candidate_token_ids=candidates
        )


def test_packed_beam_and_sample_share_teacher_forced_policy(tmp_path):
    inputs, base, batch = tiny_tiger()
    model = RTConditionalTiger(base).eval()
    torch.manual_seed(73)
    with torch.no_grad():
        model.conditioner[-1].weight.normal_(std=0.15)
    batch = dict(batch, omega=torch.tensor([0.15, 0.9]))
    encoded = model._history_encoder_outputs(batch)
    item_ids = torch.randint(len(inputs.tokens), (2, 100))
    candidates = inputs.tokens[item_ids]
    for width in (1, 10, 100):
        targets = candidates[:, :width]
        teacher = model.candidate_token_logits(batch, candidate_token_ids=targets)
        prefix = targets.new_full((2, width, 1), model.decoder_start_token_id)
        with model.decoder_condition(batch["omega"]):
            for depth in range(targets.size(-1)):
                torch.testing.assert_close(_logits(model, encoded, prefix), teacher[:, :, depth])
                prefix = torch.cat((prefix, targets[:, :, depth : depth + 1]), dim=2)
    trie = SIDTrie(inputs.tokens, "cpu")
    ids, score = model.decode(batch, trie, decoder="beam", k=100)
    sids = inputs.tokens[ids - 1]
    logits = model.candidate_token_logits(batch, candidate_token_ids=sids)
    from scripts.beauty_conditional.train import EligibleTrie, unique_history
    expected_scores = EligibleTrie(inputs.tokens, "cpu").transitions(
        logits, ids, unique_history(batch)
    )[0].sum(-1)
    torch.testing.assert_close(score, expected_scores)
    rows = evaluate_grid(
        inputs,
        model,
        [batch],
        run="RT",
        split="val",
        checkpoint="toy",
        output_dir=tmp_path,
        omegas=[0.0, 1.0],
        decoders=("beam", "sample"),
        seed=17,
    )
    assert len(rows) == 4
    for row in rows:
        recs = pd.read_parquet(row["directory"] + "/recommendations.parquet")
        expected, _ = model.decode(
            dict(batch, omega=torch.full((2,), row["omega"])),
            trie,
            decoder=row["decoder"],
            generator=torch.Generator().manual_seed(17),
        )
        assert torch.equal(torch.tensor(recs.item_id.to_numpy().reshape(2, 10)), expected)
