import copy

import pytest
import torch

from scripts.beauty_conditional.rt22_model import RT22Tiger
from scripts.beauty_conditional.evaluate import decode, _logits
from scripts.beauty_conditional.train import EligibleTrie, unique_history
from test_beauty_conditional_evaluation import tiny_tiger


def test_frozen_backbone_endpoints_after_updates_and_adapter_roundtrip():
    inputs, ref, batch = tiny_tiger()
    ref.eval().requires_grad_(False)
    model = RT22Tiger(ref).eval()
    w = torch.tensor([0.0, 1.0])
    ids = inputs.tokens[batch["target_item_ids"] - 1]
    batch = dict(
        batch,
        omega=w,
        target_token_ids=ids,
        target_token_mask=torch.ones_like(ids, dtype=torch.bool),
    )
    original = ref(batch).logits.detach()
    assert model.num_projections == 11 and model.rank == 16
    assert torch.equal(model(batch).logits, original)
    assert model.model.lm_head.weight.data_ptr() != model.model.shared.weight.data_ptr()
    train_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert all(
        ".A.weight" in n or ".B.weight" in n or n.startswith("conditioner.") for n in train_names
    )
    frozen = {n: p.clone() for n, p in model.named_parameters() if n not in train_names}
    optimizer = torch.optim.AdamW(model.conditioning_parameters(), lr=0.005)
    for _ in range(2):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(batch).logits.transpose(1, 2), ids).backward()
        assert all(p.grad is None for n, p in model.named_parameters() if n in frozen)
        optimizer.step()
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)
    mixed = model(batch).logits
    assert not torch.equal(mixed[0], original[0]) and torch.equal(mixed[1], original[1])
    assert torch.equal(model(dict(batch, omega=1.0)).logits, original)
    assert torch.equal(model(dict(batch, omega=torch.ones(2))).logits, original)
    assert torch.equal(ref(batch).logits, original)
    restored = RT22Tiger(ref)
    restored.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(restored.eval()(batch).logits, mixed)
    clone = copy.deepcopy(model)
    assert torch.equal(clone(batch).logits, mixed)


@torch.inference_mode()
def test_packed_beam_projection_gates_are_per_history_and_match_teacher_forcing():
    inputs, ref, batch = tiny_tiger()
    model = RT22Tiger(ref).eval()
    torch.manual_seed(4)
    for n, p in model.named_parameters():
        if n.endswith(".B.weight") or n.startswith("conditioner.2."):
            p.normal_(std=0.1)
    w = torch.tensor([0.1, 0.85])
    batch = dict(batch, omega=w)
    trie = EligibleTrie(inputs.tokens, "cpu")
    tokens = inputs.tokens[torch.randint(len(inputs.tokens), (2, 100))]
    teacher = model.candidate_token_logits(batch, candidate_token_ids=tokens)
    encoded = model._history_encoder_outputs(batch)
    for width in (1, 10, 100):
        prefix = tokens.new_full((2, width, 1), model.decoder_start_token_id)
        with model.decoder_condition(w):
            for d in range(tokens.shape[-1]):
                torch.testing.assert_close(_logits(model, encoded, prefix), teacher[:, :width, d])
                prefix = torch.cat([prefix, tokens[:, :width, d : d + 1]], dim=2)
    item, lp = model.decode(batch, trie, decoder="beam", k=100, normalized=True)
    logits = model.candidate_token_logits(batch, candidate_token_ids=inputs.tokens[item - 1])
    target = trie.transitions(logits, item, unique_history(batch))[0].sum(-1)
    torch.testing.assert_close(lp, target)
    for dec in ("beam", "sample"):
        opts = dict(decoder=dec, k=10, normalized=True)
        a, _ = model.decode(
            dict(batch, omega=1.0), trie, **opts, generator=torch.Generator().manual_seed(7)
        )
        b, _ = decode(ref, batch, trie, **opts, generator=torch.Generator().manual_seed(7))
        assert torch.equal(a, b)
    with pytest.raises(RuntimeError, match="scope"):
        model.base.candidate_token_logits(batch, candidate_token_ids=tokens)
