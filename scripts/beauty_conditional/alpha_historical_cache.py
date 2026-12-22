"""Rebuild the historical Beauty C*I*H recipe with train-only rating means."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from flowrec.rewards.mix import MultiplicativeRewardModel
from flowrec.rewards.sasrec import SASRecRewardConfig, SASRecRewardModel
from flowrec.rewards.similarity import SimilarityRewardConfig, SimilarityRewardModel
from flowrec.trajectories.semantic import SemanticTrajectoryBatch
from scripts.beauty_conditional.alpha_cache import ALPHAS, log_normalizers, verify_normalization
from scripts.beauty_conditional.inputs import ROOT, load_inputs, read_json, require

DEFAULT_SOURCE = ROOT / "artifacts/beauty_conditional_20261203/inputs.local.json"
DEFAULT_DEST = ROOT / "artifacts/beauty_alpha_tb_local/cache_historical"
DEFAULT_BUNDLE = ROOT.parent / "results/direct_reward_local_inputs_20261103/bundle"
RUN_CONFIG = ROOT / ("artifacts/global_time_aux_transfer_20261117/source_audit/beauty/retrieved/"
                     "hse-hpc/configs/generated/gflow_phase_recalibration_20260926/beauty/beauty_tb_rp16_rho1_s42.json")


def legacy_module(path, digest):
    require(sha256_file(path) == digest, f"Historical source changed: {path}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def train_journal(interactions, train_examples):
    cutoffs = train_examples.groupby("user_id").target_position.max()
    return interactions.loc[interactions.position <= interactions.user_id.map(cutoffs)]


def trajectories(batch, items, tokens):
    sids = tokens[(items - 1).clamp_min(0)]
    return SemanticTrajectoryBatch(sids, torch.ones_like(sids, dtype=torch.bool),
                                   items == batch["target_item_ids"][:, None],
                                   extra={"candidate_item_ids": items})


def catalog_base(batch, tokens, mix, cos_table):
    collaborative, interaction, _ = mix.components
    history = batch["history_item_ids"].masked_fill(~batch["history_mask"], 0)
    target = batch["target_item_ids"]
    observed = torch.cat((history, target[:, None]), dim=1)
    sparse_i = interaction(batch, trajectories(batch, observed, tokens))
    # Repeated item IDs have identical multipliers (the reward model aggregates
    # their history ratings first). Scatter the same value once per catalog cell.
    c = collaborative.transform_scores(collaborative.sasrec_model.score_items(batch))
    i = torch.ones_like(c).scatter_(1, observed, sparse_i)
    base = (c[:, 1:] * i[:, 1:] * cos_table[target - 1]).clamp_min(mix.reward_epsilon)
    return base, int(((sparse_i != 1) & (observed != 0)).sum())


@torch.inference_mode()
def prepare(source, destination, bundle, batch_size, run_config=RUN_CONFIG):
    require(batch_size > 0 and not destination.exists(), f"Invalid batch size or existing output: {destination}")
    config = read_json(source)
    inputs = load_inputs(config)
    root = ROOT / config["paths"]["output_root"]
    manifest = read_json(root / "manifest.json")
    hashes = {f["path"]: f["sha256"] for f in read_json(bundle.parent / "source_manifest.json")["files"]}
    source_hashes = {}

    def verified(relative):
        path = bundle / relative
        digest = sha256_file(path)
        require(digest == hashes[str(relative)], f"Historical source mismatch: {path}")
        source_hashes[str(relative)] = digest
        return path

    run = read_json(run_config)["method"]
    archived = read_json(verified(Path(run["reward_cache_path"]) / "manifest.json"))
    recipe = read_json(verified("configs/generated/acyclic_mixed_reward_ablation_20260827/cache/beauty.json"))
    method = recipe["method"]
    c_cfg, i_cfg, h_cfg = method["reward"]["components"]
    require(method["reward_model"] == "multiply" and all(c["weight"] == 1 for c in (c_cfg, i_cfg, h_cfg))
            and (c_cfg["transform"], i_cfg["reward_mode"], h_cfg["mode"], h_cfg["sharpness"]) ==
            ("softplus", "item_centered", "embedding_cosine", 1.0), "Unexpected historical reward spec")
    export = Path("artifacts/topk_recs/reward_grid_20260827/merged/beauty")
    provenance = read_json(verified(export / "manifest.json"))
    table = pd.read_parquet(verified(export / "item_features.parquet"))
    m = len(inputs.tokens)
    require(table.raw_item_id.tolist() == inputs.dm.id2item[1:] and
            np.array_equal(table.item_id, np.arange(1, m + 1)), "Historical item mapping mismatch")
    for key in ("reviews", "metadata", "semantic_ids"):
        require(provenance[key]["sha256"] == config["input_sha256"][key], f"Historical {key} mismatch")
    embeddings = torch.load(verified(export / "content_embeddings.pt"), map_location="cpu", weights_only=True)
    require(len(embeddings) == m and torch.isfinite(embeddings).all() and (embeddings.norm(dim=1) > 0).all(),
            "Invalid content embeddings")
    sim = SimilarityRewardModel(SimilarityRewardConfig(mode=h_cfg["mode"], sharpness=h_cfg["sharpness"]),
                                item_embeddings=torch.cat((torch.zeros_like(embeddings[:1]), embeddings)))
    embeddings = sim.item_embeddings[1:]
    cosine = (embeddings @ embeddings.T).add_(1).div_(2).clamp_min_(sim.cfg.reward_epsilon)
    teacher_source = legacy_module(bundle.parent / "sasrec_source.py",
                                   "b0fdbf4d5380b2e9756782202274db48e75fbf260f5b402b3f244360ef3aca27")
    payload = torch.load(verified(method["sasrec"]["checkpoint_path"]), map_location="cpu", weights_only=True)
    teacher = teacher_source.SASRec(teacher_source.SASRecConfig(**payload["model_config"])).eval()
    teacher.load_state_dict(payload["model_state_dict"], strict=True)
    require(all(torch.equal(t, inputs.teacher.state_dict()[k]) for k, t in teacher.state_dict().items()),
            "Historical SASRec weights differ from authenticated Beauty teacher")
    collaborative = SASRecRewardModel(teacher, SASRecRewardConfig(transform=c_cfg["transform"]))
    legacy = legacy_module(bundle.parent / "amazon_log_source.py",
                           "6f5fbac982ecf236e1f394d48ad672209c4b0aad466db3de740e2c819ad535eb")
    interaction_cfg = legacy.AmazonLogRewardConfig(reward_mode=i_cfg["reward_mode"])
    train = train_journal(inputs.dm.interactions, inputs.dm.train_dataset.examples)
    counts = np.bincount(train.item_id, minlength=m + 1)[1:]
    require(np.array_equal(counts, pd.read_parquet(root / "inputs/item_features.parquet").pop_train),
            "Rating reference rows differ from verified train journal")
    means, global_mean = legacy.compute_item_mean_ratings(train.item_id.to_numpy(), train.rating.to_numpy(),
                                            num_items=m + 1, shrinkage=interaction_cfg.item_mean_shrinkage)
    interaction = legacy.AmazonLogRewardModel(interaction_cfg, item_mean_rating=means, global_mean_rating=global_mean)
    mix = MultiplicativeRewardModel([collaborative, interaction, sim], reward_epsilon=method["reward_epsilon"])
    novelty = inputs.novelty[1:].numpy()
    dataset, collate = create_indexed_parts(inputs.dm, None)
    n = len(dataset)
    require((n, m) == (archived["num_examples"], archived["num_catalog_items"]), "Historical cache shape mismatch")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "cache"
        folder.mkdir()
        base = np.lib.format.open_memmap(folder / "base_reward.npy", mode="w+", dtype="f4", shape=(n, m))
        z = np.empty((n, len(ALPHAS)), dtype=np.float64)
        checks, nonneutral = [], 0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = collate(range(start, end))
            require(torch.equal(batch["example_indices"], torch.arange(start, end)), "Unexpected train row order")
            for ratings in (batch["target_ratings"], batch["history_ratings"][batch["history_mask"]]):
                require(((ratings >= 1) & (ratings <= 5)).all(), "Missing or invalid real rating")
            reward, count = catalog_base(batch, inputs.tokens, mix, cosine)
            base[start:end] = reward.numpy()
            nonneutral += count
            z[start:end] = log_normalizers(base[start:end], novelty)
            if start == 0 or start <= n//2 < end or end == n:
                # Check persisted rows against the actual candidate-scoring modules.
                for row in sorted({0, end - start - 1}):
                    one = {k: v[row:row+1] for k, v in batch.items() if torch.is_tensor(v)}
                    ids = torch.arange(1, m+1)[None, :]
                    actual = mix(one, trajectories(one, ids, inputs.tokens))[0]
                    saved = torch.from_numpy(base[start + row])
                    torch.testing.assert_close(saved, actual, rtol=3e-5, atol=3e-6)
                    checks.append(dict(row=start + row, candidates=m, max_abs_error=float((saved - actual).abs().max())))
        require(nonneutral > 0, "Item-centered interaction remained neutral on all observed ratings")
        base.flush()
        np.save(folder / "novelty.npy", novelty)
        np.save(folder / "log_z.npy", z)
        worst = verify_normalization(folder, batch_size)
        meta = dict(schema=1, base_family="historical", dataset=manifest["dataset"], split=manifest["split"],
            alphas=ALPHAS, train_examples=n, catalog_items=m, input_manifest_sha256=inputs.manifest_sha256,
            ordered_examples_sha256=manifest["splits"]["train"]["ordered_examples_sha256"],
            ordered_id2item_sha256=manifest["ordered_id2item_sha256"], ordered_id2user_sha256=manifest["ordered_id2user_sha256"],
            item_features_sha256=manifest["output_sha256"]["item_features.parquet"], novelty=manifest["novelty"],
            base_reward="C * I * H at power 1, clamped to 1e-6 before novelty; float32",
            reward="base_reward * novelty**alpha; no post-composition floor",
            C="softplus(historical frozen SASRec history score), epsilon floor 1e-6",
            I="Historical item_centered, training target rating takes priority, history ratings aggregated in log space, unseen neutral",
            H="Shifted cosine between candidate and training target content embeddings, epsilon floor 1e-6",
            label_scope="Training targets and their ratings enter I/H only when building training rewards; absent at inference",
            rating_reference="Verified training journal, including initial history, excluding validation/test ratings. Historical runner used all interactions.",
            rating_reference_rows=len(train), rating_reference_global_mean=global_mean,
            historical_source_config=str(run_config.relative_to(ROOT) if run_config.is_relative_to(ROOT) else run_config),
            historical_run_sha256=sha256_file(run_config),
            historical_cache_dtype=archived["dtype"], historical_source_assets_sha256=source_hashes,
            historical_amazon_log_source_sha256=sha256_file(bundle.parent / "amazon_log_source.py"),
            historical_sasrec_source_sha256=sha256_file(bundle.parent / "sasrec_source.py"),
            historical_raw_embedding_sha256=provenance["content_embeddings_source"]["sha256"],
            teacher_checkpoint_sha256=source_hashes[method["sasrec"]["checkpoint_path"]],
            support="all one-based catalog items including history; padding excluded",
            indexing="row = ordered training example index; column = item_id - 1",
            normalization="log_z[row,alpha_index] = log(sum of R_alpha over all catalog items), float64",
            production_candidate_checks=checks, nonneutral_observed_slots=nonneutral,
            verified_normalization_rows=n, max_abs_normalized_mass_error=worst.tolist(),
            output_sha256={f.name: sha256_file(f) for f in sorted(folder.glob("*.npy"))})
        (folder / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        folder.rename(destination)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--run-config", type=Path, default=RUN_CONFIG)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print(json.dumps(prepare(args.source, args.output, args.bundle, args.batch_size, args.run_config), indent=2))
