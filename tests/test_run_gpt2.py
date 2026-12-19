"""Train tiny decoder-only models against local interactions and cached rewards."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from scripts import run_gpt2 as runner


def _setup(tmp_path: Path, *, sampler: str | None = None):
    catalog = {f"i{i}": [i // 4, i % 4 + 4] for i in range(12)}
    (tmp_path / "semantic_ids.json").write_text(json.dumps(catalog))
    reviews = tmp_path / "reviews.parquet"
    pd.DataFrame(
        [(f"u{u}", f"i{(u * 3 + j) % 12}", j) for u in range(4) for j in range(8)],
        columns=["reviewerID", "asin", "unixReviewTime"],
    ).to_parquet(reviews)
    profile = {"semantic_ids_dir": str(tmp_path)}
    if sampler:
        profile["method_config"] = {
            "reward_cache_path": str(tmp_path),
            "candidate_sampler": sampler,
            "num_negative_samples": 2,
            "sft_weight": 0.0,  # Isolate the gradient through candidate scoring.
        }
    config = runner.build_experiment_config(
        dataset_name="beauty",
        seed=42,
        model_yaml={
            "defaults": {
                "ks": [1, 2],
                "model": {"embedding_dim": 16, "num_heads": 2, "num_layers": 1, "dim_feedforward": 32},
            },
            "datasets": {"beauty": profile},
        },
        amazon_yaml={
            "datasets": {"beauty": {"reviews_path": str(reviews)}},
            "gpt2": {"batch_size": 4, "num_workers": 0, "pin_memory": False},
            "max_history_len": 4,
            "filter_reviews_to_metadata": False,
            "filter_cold_items_after_split": False,
        },
        yambda_yaml={},
        trainer_yaml={},
        method_override="gflow" if sampler else None,
    )
    path = tmp_path / "gpt2_model.yaml"
    data = runner.build_data_module(runner.build_data_config(config, config_path=path))
    data.setup()
    model = runner.build_model(config, data)
    method = runner.build_method(config, model, data=data, config_path=path)
    return data, model, method


def _write_cache(tmp_path, data, *, corrupt=False):
    examples = data.train_dataset.examples.groupby("user_id").tail(2)
    targets = torch.tensor(examples["target_item_id"].to_numpy(), dtype=torch.long)
    target_rows = runner.item_id_to_semantic_row(data)[targets]
    if corrupt:
        target_rows[0] = -1
    rewards = torch.arange(len(examples) * len(data.semantic_ids)).reshape(len(examples), -1).float() + 1
    torch.save(
        {"full_rewards": rewards, "reward_sum": rewards.sum(1), "target_semantic_row_ids": target_rows},
        tmp_path / "shard.pt",
    )
    (tmp_path / "manifest.json").write_text(json.dumps({
        "split": "train",
        "per_user_last_n": 2,
        "num_examples": len(examples),
        "shards": [{"path": "shard.pt"}],
    }))
    return rewards, targets, target_rows


def test_gpt2_sft_keeps_dense_training_without_cache(tmp_path):
    data, model, method = _setup(tmp_path)
    assert data.cfg.train_example_layout == "dense_causal"
    batch = next(iter(runner.build_train_dataloader(data, method)))
    assert torch.isfinite(method.compute_loss(model, batch).loss)


@pytest.mark.parametrize("sampler", ["random", "q", "policy"])
def test_gpt2_gflow_uses_subset_cache_rows_after_shuffling(tmp_path, sampler):
    data, model, method = _setup(tmp_path, sampler=sampler)
    assert data.cfg.train_example_layout == "prefix_target"
    rewards, targets, target_rows = _write_cache(tmp_path, data)
    loader = runner.build_train_dataloader(data, method)
    assert len(loader.dataset) == len(rewards) < len(data.train_dataset)

    batch = next(iter(loader))
    indices = batch["example_indices"]
    assert torch.equal(batch["target_item_ids"], targets[indices])
    out = method.compute_loss(model, batch, step=1)
    rows = out.extra["trajectories"].candidate_item_row_ids
    rows = torch.where(rows >= 0, rows, target_rows[indices, None])
    torch.testing.assert_close(out.extra["rewards"], rewards[indices].gather(1, rows))
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_gpt2_gflow_rejects_cache_with_wrong_targets(tmp_path):
    data, _, method = _setup(tmp_path, sampler="random")
    _write_cache(tmp_path, data, corrupt=True)
    with pytest.raises(ValueError, match="cache targets"):
        runner.build_train_dataloader(data, method)
