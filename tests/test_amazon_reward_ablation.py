"""Exercise the standalone Amazon sweep against the current GFlow API."""

import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest
import torch

from flowrec.models.sasrec import SASRec, SASRecConfig
from scripts import smoke_test

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "exp4-reward-ablations"))
import rewards_ablation_amazon as sweep  # noqa: E402


@pytest.fixture
def data(tmp_path):
    inputs = [tmp_path / name for name in ("reviews.jsonl", "metadata.jsonl", "ids.json")]
    smoke_test.write_synthetic_data(*inputs)
    dm = smoke_test.build_data_module(*inputs, seed=42)
    dm.setup()
    return dm


@pytest.fixture
def teacher(data):
    cfg = SASRecConfig(
        item_vocab_size=data.item_vocab_size, max_history_len=data.cfg.max_history_len,
        d_model=8, nhead=2, num_layers=1,
    )
    return SASRec(cfg).eval().requires_grad_(False)


@pytest.mark.parametrize("dataset", ["beauty", "beauty_2023", "instruments"])
def test_amazon_config_selects_tiger_overrides(tmp_path, dataset):
    configs = sweep.load_exp_configs(ROOT / "configs" / "exp4-reward_ablation")
    yaml = configs["datasets"]["beauty" if dataset == "instruments" else dataset]
    directory = tmp_path / dataset
    if dataset == "beauty_2023":
        directory /= "for_tiger"
    directory.mkdir(parents=True)
    cfg, _ = sweep.build_data_config(
        dataset, yaml, seed=1, semantic_dir=tmp_path, user_hash_mod=0, args=Namespace()
    )
    assert cfg.semantic_id_path == directory / "semantic_ids.json"
    assert sweep.rqvae_checkpoint_path(tmp_path, dataset) == directory / "model.pt"


def test_same_size_checkpoint_with_different_catalog_is_rejected(data, tmp_path):
    model = smoke_test.build_tiny_tiger(data)
    state = model.state_dict()
    state["item_semantic_ids"] = state["item_semantic_ids"].flip(0)
    path = tmp_path / "wrong.pt"
    torch.save({"model_state_dict": state}, path)
    with pytest.raises(ValueError, match="semantic-ID catalog"):
        sweep.load_sft_checkpoint(model, path)


@pytest.mark.parametrize("column", ["overall", "rating"])
def test_rating_prior_supports_both_amazon_schemas(tmp_path, data, teacher, column):
    path = tmp_path / "ratings.parquet"
    pd.DataFrame({"asin": ["I000", "I001"], column: [1.0, 5.0]}).to_parquet(path)
    factory = sweep.RewardComponentFactory(
        dm=data, sasrec=teacher, row_to_item=sweep.semantic_row_to_item_id(data),
        rqvae_model_path=None, embeddings_path=None, reviews_path=path, item_key="asin",
        sasrec_transform="softplus", sasrec_temperature=1.0,
    )
    prior = factory.build("rating").item_multiplier
    assert prior[data.item2id["I000"]] < 1 < prior[data.item2id["I001"]]
    assert prior[data.item2id["I002"]] == 1


def reward_inputs(data, teacher):
    rows = sweep.semantic_row_to_item_id(data)
    reward = sweep.build_reward_model("sasrec", sasrec=teacher, row_to_item=rows)
    return dict(
        dm=data, reward_names=["sasrec"], reward_models={"sasrec": reward},
        degrees=[4.0], item_tokens=sweep.semantic_item_tokens(data),
        row_to_item=rows, item_to_row=sweep.item_id_to_semantic_row(data),
        device=torch.device("cpu"), batch_size=4, example_infos=[],
    )


def test_partial_logz_and_candidate_rewards_match_shuffled_catalog(data, teacher, tmp_path):
    inputs = reward_inputs(data, teacher)
    reward = inputs["reward_models"]["sasrec"]
    payload = sweep.precompute_logz(**inputs, max_batches=1)
    sums = payload["rewards"]["sasrec__deg4"]["reward_sum"]
    assert payload["partial"] and len(sums) == 4 < len(data.train_dataset)
    batch = next(iter(sweep.indexed_train_loader(data, shuffle=True, seed=81, max_examples=4)))
    indices = batch["example_indices"]
    assert sorted(indices.tolist()) == list(range(4))
    assert not torch.equal(indices, torch.arange(4))

    full = sweep.live_catalog_rewards(
        reward, batch, item_tokens=inputs["item_tokens"], row_to_item=inputs["row_to_item"]
    )
    expected = sweep.powered_rewards(full, 4.0)
    torch.testing.assert_close(sums[indices], expected.sum(1))
    cache = sweep.AmazonRewardCache(data, reward, sums, 4.0)
    requested = torch.tensor([[-1, 3, 5]]).repeat(4, 1)
    selected, selected_sums, _ = cache.select_candidates(indices, requested, inputs["device"])
    requested[:, 0] = inputs["item_to_row"][batch["target_item_ids"]]
    torch.testing.assert_close(selected, expected.gather(1, requested))
    torch.testing.assert_close(selected_sums, sums[indices])
    with pytest.raises(IndexError, match="outside"):
        cache.select_candidates(torch.tensor([4]), requested[:1], inputs["device"])

    student = smoke_test.build_tiny_tiger(data)
    sampler = sweep.build_curriculum_sampler(
        sasrec=teacher, model=student, item_to_row=inputs["item_to_row"], curriculum_steps=10,
        num_negatives=3, num_random_negatives=1, include_positive=False,
    )
    method = sweep.build_gflow_method(
        reward_model=reward, sampler=sampler, reward_sum=sums, cache_path=tmp_path / "logz.pt",
        dm=data, degree=4.0, tiger_cfg={}, gflow_weight=0.25,
    )
    out = method.training_step(student, batch, step=1)
    trajectories = out.extra["trajectories"]
    assert trajectories.num_candidates == 3 and not trajectories.is_positive.any()
    rows = trajectories.candidate_item_row_ids
    assert all(row.unique().numel() == 3 for row in rows)
    torch.testing.assert_close(out.extra["rewards"], expected.gather(1, rows))
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert any(p.grad is not None for p in student.parameters())


def test_logz_reuse_requires_matching_inputs(data, teacher, tmp_path, monkeypatch):
    inputs = reward_inputs(data, teacher)
    path = tmp_path / "full.pt"
    ckpt = tmp_path / "teacher.pt"
    ckpt.write_bytes(b"first")
    calls = []
    compute = sweep.precompute_logz

    def track(*args, **kwargs):
        calls.append(1)
        return compute(*args, **kwargs)

    monkeypatch.setattr(sweep, "precompute_logz", track)

    def load():
        identity = sweep.reward_cache_identity(data, ckpt, "softplus", 1.0)
        return sweep.load_or_compute_logz(path, recompute=False, cache_identity=identity, **inputs)

    assert not load()["partial"]
    load()
    assert len(calls) == 1
    inputs["degrees"] = [4.000001]
    assert set(load()["rewards"]) == {"sasrec__deg4", "sasrec__deg4.000001"}
    ckpt.write_bytes(b"new teacher")
    assert set(load()["rewards"]) == {"sasrec__deg4.000001"}
    assert len(calls) == 3
