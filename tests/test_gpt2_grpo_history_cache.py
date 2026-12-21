"""GRPO candidate scoring on GPT-2 with the shared history cache and chunking."""
from __future__ import annotations

import copy

import pytest
import torch

from flowrec.ft_methods.gpt2_history_cache import run_candidate_chunks
from flowrec.ft_methods.mini_one_rec.config import MiniOneRecConfig
from flowrec.ft_methods.mini_one_rec.method import MiniOneRecMethod
from flowrec.models.gpt2 import GPT2RecModel

ATOL = 2e-6
RTOL = 3e-4
CATALOG = torch.tensor([[1, 4, 7], [1, 4, 8], [1, 5, 9], [2, 6, 10]])


def _tiny_model(*, dropout: float = 0.0) -> GPT2RecModel:
    torch.manual_seed(17)
    return GPT2RecModel(
        codebook_size=4,
        sem_id_len=3,
        semantic_id_mapping={str(i): sid.tolist() for i, sid in enumerate(CATALOG)},
        embedding_dim=8,
        num_heads=2,
        num_layers=2,
        dim_feedforward=16,
        max_position_embeddings=32,
        dropout=dropout,
        attention_dropout=dropout,
        residual_dropout=dropout,
        embedding_dropout=dropout,
    ).train()


def _batch() -> dict[str, torch.Tensor]:
    history = torch.tensor([
        [[1, 4, 7], [2, 6, 10]],
        [[0, 0, 0], [1, 5, 9]],
    ])
    return {
        "user_ids": torch.arange(2),
        "history_token_ids": history,
        "history_token_mask": history.ne(0),
        "target_token_ids": CATALOG[[1, 3]],
        "target_token_mask": torch.ones((2, 3), dtype=torch.bool),
        "target_item_ids": torch.tensor([1, 3]),
    }


def _grads(loss: torch.Tensor, model: torch.nn.Module) -> list[torch.Tensor]:
    params = tuple(model.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return [torch.zeros_like(param) if grad is None else grad for param, grad in zip(params, grads)]


def _method(**kwargs) -> MiniOneRecMethod:
    return MiniOneRecMethod(MiniOneRecConfig(num_rollouts=4, evaluate_generation=False, **kwargs))


def test_gpt2_flags_default_off_and_roundtrip():
    cfg = MiniOneRecConfig()
    assert cfg.gpt2_shared_history_cache is False
    assert cfg.gpt2_candidate_chunk_size is None
    assert cfg.gpt2_checkpoint_candidates is False
    parsed = MiniOneRecConfig.from_dict({
        "gpt2_shared_history_cache": True,
        "gpt2_candidate_chunk_size": 4,
        "gpt2_checkpoint_candidates": True,
    }).to_dict()
    assert parsed["gpt2_shared_history_cache"] is True
    assert parsed["gpt2_candidate_chunk_size"] == 4
    assert parsed["gpt2_checkpoint_candidates"] is True
    with pytest.raises(ValueError, match="chunk_size"):
        MiniOneRecConfig(gpt2_candidate_chunk_size=0)


@pytest.mark.parametrize("valid_actions", [False, True])
def test_cached_token_logprobs_match_legacy_and_keep_reference_frozen(valid_actions: bool):
    model = _tiny_model().eval()
    reference = copy.deepcopy(model).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    tokens = CATALOG.unsqueeze(0).expand(2, -1, -1).contiguous()
    mask = torch.ones_like(tokens, dtype=torch.bool)
    batch = _batch()

    def method(cache: bool) -> MiniOneRecMethod:
        return _method(rollout_constrain_valid_sequences=valid_actions, gpt2_shared_history_cache=cache)

    legacy = method(False)._candidate_token_logprobs(model, batch, tokens, mask)
    cached = method(True)._candidate_token_logprobs(model, batch, tokens, mask)
    weights = torch.tensor([0.2, -0.1, 0.4, 0.7]).view(1, 4, 1)
    legacy_grads = _grads((legacy * weights).sum(), model)
    cached_grads = _grads((cached * weights).sum(), model)
    torch.testing.assert_close(cached, legacy, atol=ATOL, rtol=RTOL)
    for actual, expected in zip(cached_grads, legacy_grads):
        torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)

    with torch.no_grad():
        method(True)._candidate_token_logprobs(reference, batch, tokens, mask)
    assert all(parameter.grad is None for parameter in reference.parameters())
    assert any(grad.abs().sum().item() > 0 for grad in cached_grads)


def test_checkpoint_recompute_stays_in_eval_after_train_is_restored():
    class Probe(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.25))
            self.seen: list[bool] = []

    probe = Probe().eval()
    ids = torch.arange(6, dtype=torch.float32).view(1, 3, 2)
    mask = torch.ones(1, 3, 2, dtype=torch.bool)

    def score(_batch, chunk_ids, _mask):
        probe.seen.append(probe.training)
        return probe.scale * chunk_ids.sum(dim=-1, keepdim=True)

    scored = run_candidate_chunks(
        score,
        probe,
        ids,
        mask,
        {"unused": torch.tensor(1.0)},
        chunk_size=1,
        checkpoint_chunks=True,
    )
    probe.train()
    scored.sum().backward()
    assert probe.seen == [False, False, False, False, False, False]
    assert probe.training is True
    assert probe.scale.grad is not None


def test_checkpointed_chunks_match_plain_gradients_after_returning_to_train():
    plain_model = _tiny_model(dropout=0.5).eval()
    checkpoint_model = copy.deepcopy(plain_model).eval()
    tokens = CATALOG.unsqueeze(0).expand(2, -1, -1).contiguous()
    mask = torch.ones_like(tokens, dtype=torch.bool)
    batch = _batch()

    def method(checkpoint: bool) -> MiniOneRecMethod:
        return _method(
            rollout_constrain_valid_sequences=True,
            gpt2_shared_history_cache=True,
            gpt2_candidate_chunk_size=1,
            gpt2_checkpoint_candidates=checkpoint,
        )

    plain = method(False)._candidate_token_logprobs(plain_model, batch, tokens, mask)
    checked = method(True)._candidate_token_logprobs(checkpoint_model, batch, tokens, mask)
    plain_model.train()
    checkpoint_model.train()
    plain_grads = _grads(plain.sum(), plain_model)
    checked_grads = _grads(checked.sum(), checkpoint_model)
    torch.testing.assert_close(checked, plain, atol=ATOL, rtol=RTOL)
    for actual, expected in zip(checked_grads, plain_grads):
        torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    assert plain_model.training and checkpoint_model.training
