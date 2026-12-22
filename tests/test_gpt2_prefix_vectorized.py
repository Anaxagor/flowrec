"""Preserve prompt order/padding and avoid one CUDA sync per candidate row."""
import pytest
import torch

from flowrec.models.gpt2 import GPT2RecModel


@pytest.fixture
def model():
    return GPT2RecModel(codebook_size=4, sem_id_len=3, embedding_dim=8,
                        num_heads=2, num_layers=1, dim_feedforward=16,
                        max_position_embeddings=16, dropout=0.)


@pytest.mark.parametrize("dense", [False, True])
def test_prompt_matches_row_reference_without_per_row_nonzero(model, dense):
    tokens = torch.tensor([[0, 1, 0, 4, 7, 0], [2, 5, 8, 1, 4, 7],
                           [1, 4, 7, 0, 0, 0]]).repeat(24, 1)
    mask = tokens.ne(0)
    trim = 2 if dense else 0
    rows = [row[valid][:(-trim if trim else None)] for row, valid in zip(tokens, mask)]
    width = max(len(row) for row in rows)
    expected = torch.full((len(rows), width), model.pad_token_id)
    expected_mask = torch.zeros_like(expected)
    for index, row in enumerate(rows):
        expected[index, -len(row):] = row
        expected_mask[index, -len(row):] = 1
    batch = ({"input_token_ids": tokens, "token_attention_mask": mask} if dense else
             {"history_token_ids": tokens.reshape(-1, 2, 3),
              "history_token_mask": mask.reshape(-1, 2, 3)})
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual, actual_mask = model._scoring_prefix(batch)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_mask, expected_mask)
    nonzero_calls = sum(event.count for event in profile.key_averages() if event.key == "aten::nonzero")
    assert nonzero_calls <= 2, "Prompt construction must not synchronize once per row"


@pytest.mark.parametrize("dense", [False, True])
def test_empty_history_still_rejected(model, dense):
    tokens = torch.tensor([[1, 4, 0]]) if dense else torch.zeros(1, 1, 3, dtype=torch.long)
    batch = ({"input_token_ids": tokens, "token_attention_mask": tokens.ne(0)} if dense else
             {"history_token_ids": tokens, "history_token_mask": tokens.ne(0)})
    with pytest.raises(ValueError):
        model._scoring_prefix(batch)
