"""Reconstruct and authenticate Beauty 2014 LOO inputs. Run as a module from the repo."""
import argparse
import gc
import hashlib
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml

from flowrec.data.datamodule import AmazonReviewDataConfig, AmazonReviewDataModule
from flowrec.evaluation.topk_recommendations import sha256_file
from flowrec.item_representation.semantic_id.rqvae import load_rqvae_checkpoint
from flowrec.models.sasrec import SASRec, SASRecConfig
from scripts.run_tiger import build_data_config, build_data_module, build_model

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-6
COUNTS = {"train": 131413, "validation": 22363, "test": 22363}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def paths_for(config):
    paths = {key: (ROOT / value).resolve() for key, value in config["paths"].items()}
    for key in ("tiger", "sasrec"):
        directory = paths[key + "_checkpoint"].parent
        paths[key + "_provenance"] = directory / "provenance.json"
        provenance = read_json(paths[key + "_provenance"])
        require(provenance["split"] == "loo_split" and provenance["dataset"] == "beauty",
                f"Wrong {key} provenance")
        for filename in provenance["metadata_sha256"]:
            paths[key + "/" + filename] = directory / filename
    rq = paths["rqvae_dir"]
    paths.update(rqvae_model=rq / "model.pt", rqvae_ids=rq / "semantic_ids.json",
                 rqvae_config=rq / "config.json", rqvae_metadata=rq / "semantic_id_metadata.json")
    return paths


def verify_files(config, paths):
    hashes = {key: sha256_file(path) for key, path in paths.items()
              if key not in {"rqvae_dir", "output_root"}}
    expected = dict(config["input_sha256"])
    for model in ("tiger", "sasrec"):
        provenance = read_json(paths[model + "_provenance"])
        require(provenance["sha256"] == expected[model + "_checkpoint"], f"Wrong {model} checkpoint")
        expected.update({model + "/" + key: value for key, value in provenance["metadata_sha256"].items()})
    for key, value in expected.items():
        require(hashes[key] == value, f"Input checksum mismatch for {key}")
    return hashes


def examples_by_split(dm):
    return {"train": dm.train_dataset.examples, "validation": dm.val_dataset.examples,
            "test": dm.test_dataset.examples}


def mapping_digest(items):
    return hashlib.sha256(json.dumps(list(items), ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def teacher_mapping(paths):
    # Reproduce the supervised teacher's dense-causal data separately. Its
    # serialized checkpoint has a vocabulary size, but no raw-ASIN map.
    data = yaml.safe_load(paths["sasrec_dataset_config"].read_text())
    entry = dict(data["datasets"]["beauty"])
    overrides = {**data["sasrec"], **entry.pop("sasrec", {})}
    values = {k: data[k] for k in {f.name for f in fields(AmazonReviewDataConfig)} if k in data}
    values.update(entry)
    values.update(overrides)
    values.update(reviews_path=paths["reviews"], metadata_path=paths["metadata"], num_workers=0)
    dm = AmazonReviewDataModule(AmazonReviewDataConfig(**values))
    dm.setup()
    summary = read_json(paths["sasrec/training_summary.json"])
    trial = read_json(paths["sasrec/best_trial.json"])
    candidates = [r for r in summary["runs"] if r["best_epoch"] == trial["best_epoch"]
                  and abs(r["best_metric"] - trial["best_value_val_ndcg10"]) < 1e-10]
    require(len(candidates) == 1, "Ambiguous SASRec run in checkpoint provenance")
    source = candidates[0]["dataset"]
    require(dm.cfg.train_example_layout == source["train_example_layout"] and
            dm.cfg.positive_criterion == source["positive_criterion"], "Teacher split preprocessing differs")
    for dataset, key in [(dm.train_dataset, "num_train_examples"), (dm.val_dataset, "num_val_examples"),
                         (dm.test_dataset, "num_test_examples"), (dm.interactions, "num_interactions")]:
        require(len(dataset) == source[key], f"Teacher dataset mismatch for {key}")
    result = list(dm.id2item)
    require(len(result) == source["item_vocab_size"], "Teacher item vocabulary mismatch")
    return result, candidates[0]["seed"]


def prepare_archived_tiger(model):
    """Preserve distinct input/output weights before loading the original TIGER SFT state."""
    # Transformers 5 can initially share these parameters even with tying disabled.
    # Keep the parameter layout of unrelated FlowRec training and AdamW resumes intact.
    head = model.model.lm_head
    if head.weight is model.model.shared.weight:
        head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=head.weight.requires_grad)
    model.model.config.tie_word_embeddings = False
    return model


def build_base(config, paths):
    source = paths["tiger/run_config.json"]
    run = read_json(source)
    run["data"].update(reviews_path=str(paths["reviews"]), metadata_path=str(paths["metadata"]),
                       semantic_id_path=str(paths["semantic_ids"]))
    cfg = build_data_config(run, config_path=source)
    cfg = replace(cfg, num_workers=0, persistent_workers=False, pin_memory=False,
                  include_raw_in_batch=True, **config.get("input_batching", {}))
    dm = build_data_module(cfg)
    dm.setup()
    counts = {split: len(frame) for split, frame in examples_by_split(dm).items()}
    require(counts == COUNTS and dm.num_items == 12101 and dm.sid_len == 4 and
            cfg.max_history_len == 20 and cfg.split_strategy == "leave_one_out", "Beauty split mismatch")
    model = prepare_archived_tiger(build_model(run, dm, config_path=source))
    weights = torch.load(paths["tiger_checkpoint"], map_location="cpu", weights_only=True)["model_state_dict"]
    require(torch.equal(model.item_semantic_ids, weights["item_semantic_ids"]), "Checkpoint SID rows differ")
    model.load_state_dict(weights, strict=True)
    model.eval()
    payload = torch.load(paths["sasrec_checkpoint"], map_location="cpu", weights_only=True)
    teacher = SASRec(SASRecConfig(**payload["model_config"]))
    teacher.load_state_dict(payload["model_state_dict"], strict=True)
    teacher.eval().requires_grad_(False)
    require(teacher.cfg.item_vocab_size == dm.item_vocab_size, "Wrong SASRec embedding rows")
    tokens = torch.tensor([dm.semantic_ids[item] for item in dm.id2item[1:]], dtype=torch.long)
    require(tokens.unique(dim=0).size(0) == dm.num_items, "Ambiguous SID leaf")
    return dm, model, teacher, tokens


def split_diagnostics(dm):
    reports = {}
    for split, frame in examples_by_split(dm).items():
        digest = hashlib.sha256()
        repeated = 0
        longest = 0
        shortest = 20
        min_eligible = dm.num_items
        for row in frame.itertuples(index=False):
            history = row.history_item_ids
            length = len(history)
            shortest, longest = min(length, shortest), max(length, longest)
            repeated += int(row.target_item_id in history)
            min_eligible = min(min_eligible, dm.num_items - len(set(history)))
            key = [row.user_id, row.target_position, row.target_item_id, length, *history]
            digest.update(np.asarray(key, dtype="<i4").tobytes())
        require(shortest >= 1 and longest == 20 and min_eligible >= 100,
                f"Invalid history lengths / eligibility on {split}")
        reports[split] = dict(examples=len(frame), unique_users=int(frame.user_id.nunique()),
                min_history=shortest, max_history=longest, min_eligible_items=min_eligible,
                targets_in_history=repeated, ordered_examples_sha256=digest.hexdigest())
    return reports


def catalog_features(dm):
    splits = examples_by_split(dm)
    first_holdout = splits["validation"].set_index("user_id").target_position
    last_holdout = splits["test"].set_index("user_id").target_position
    train_ends = splits["train"].groupby("user_id").target_position.max().reindex(first_holdout.index)
    require(first_holdout.index.is_unique and last_holdout.index.is_unique and
            (train_ends == first_holdout - 1).all() and
            (last_holdout.reindex(first_holdout.index) == first_holdout + 1).all(), "LOO boundaries differ")
    interactions = dm.interactions
    events = interactions[interactions.position < interactions.user_id.map(first_holdout)]
    require(len(events) + 2 * len(first_holdout) == len(interactions), "Held-out rows in training journal")
    counts = np.bincount(events.item_id.to_numpy(), minlength=dm.item_vocab_size)[1:]
    table = pd.DataFrame(dict(item_id=np.arange(1, dm.item_vocab_size), raw_item_id=dm.id2item[1:],
                              pop_train=counts))
    scaled = -np.log1p(counts.astype(np.float64))
    table["novelty"] = (EPS + (1 - EPS) * (scaled - scaled.min()) / np.ptp(scaled)).astype(np.float32)
    order = table.sort_values(["pop_train", "item_id"]).index
    # np.array_split assigns one extra row to the first bin for N=12101.
    bins = np.empty(len(table), dtype=np.int8)
    for decile, rows in enumerate(np.array_split(order.to_numpy(), 10), start=1):
        bins[rows] = decile
    table["popularity_decile"] = bins
    table["tail"] = bins <= 2
    tail_ids = table.loc[table["tail"], "item_id"]
    cohorts = {split: int(frame.loc[frame.target_item_id.isin(tail_ids), "user_id"].nunique())
               for split, frame in splits.items() if split != "train"}
    return table, cohorts


@torch.no_grad()
def reconstruct(paths, tokens, dm):
    cfg = read_json(paths["rqvae_config"])
    require(cfg["normalize"] == "none" and cfg["collision_policy"] == "random_append",
            "Unexpected RQ-VAE reconstruction convention")
    raw = read_json(paths["rqvae_ids"])
    codes = torch.tensor([raw[item] for item in dm.id2item[1:]])
    offsets = torch.arange(4) * cfg["rqvae"]["codebook_size"] + 1
    require(torch.equal(tokens, codes + offsets), "TIGER/RQ-VAE code mismatch")
    model, architecture, _ = load_rqvae_checkpoint(paths["rqvae_model"])
    require(architecture.num_codebooks == 3 and architecture.input_dim == 384, "Unexpected RQ-VAE")
    model.eval()
    vectors = torch.cat([model.decoder(model.quantizer.quantize_from_codes(chunk[:, :3]))
                         for chunk in codes.split(1024)])
    require(torch.isfinite(vectors).all() and torch.all(vectors.norm(dim=-1) > 0),
            "Missing RQ-VAE reconstructions")
    return vectors


@dataclass
class Inputs:
    dm: AmazonReviewDataModule
    model: torch.nn.Module
    teacher: SASRec
    tokens: torch.Tensor
    novelty: torch.Tensor
    vectors: torch.Tensor
    tail: torch.Tensor
    manifest_sha256: str


def prepare(config):
    started = perf_counter()
    paths = paths_for(config)
    root = paths["output_root"]
    dest = root / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    inputs_hash = verify_files(config, paths)
    teacher_items, teacher_seed = teacher_mapping(paths)
    gc.collect()
    dm, _, _, tokens = build_base(config, paths)
    require(teacher_items == dm.id2item, "Teacher ASIN-to-ID ordering differs from TIGER")
    details = split_diagnostics(dm)
    table, cohorts = catalog_features(dm)
    vectors = reconstruct(paths, tokens, dm)
    table.to_parquet(dest / "item_features.parquet", index=False)
    np.save(dest / "rqvae_vectors.npy", vectors.numpy(), allow_pickle=False)
    manifest = dict(schema=1, dataset="beauty_2014", split="leave_one_out",
        input_sha256=inputs_hash, paths={key: str(value) for key, value in config["paths"].items()},
        output_sha256={f: sha256_file(dest / f) for f in ("item_features.parquet", "rqvae_vectors.npy")},
        splits=details, train_journal_rows=int(table.pop_train.sum()), catalog_items=dm.num_items,
        ordered_id2item_sha256=mapping_digest(dm.id2item), ordered_id2user_sha256=mapping_digest(dm.id2user),
        teacher_mapping="independent dense-causal SASRec data reconstruction, exact id2item list equality including pad",
        teacher_source_seed=teacher_seed, teacher_scores="frozen SASRec final-history logits; sigmoid once, clamp_min(1e-6); no existing cache",
        eligibility="all 12101 unique SID leaves minus last <=20 observed history items; identical across methods, no target exception",
        novelty="epsilon + (1-epsilon)*minmax(-log1p(full training journal count)), epsilon=1e-6",
        train_journal="all filtered interactions before each user's validation target_position, including initial history",
        deciles="numpy.array_split on ascending (pop_train, integer item_id); first bins take extra rows",
        tail_items=int(table["tail"].sum()), tail_cohorts=cohorts,
        rqvae_vectors="384D decoder(sum of three 32D residual codebook vectors); no normalizer; fourth SID is collision suffix",
        cpu_prepare_s=perf_counter()-started)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load_inputs(config):
    """Load verified prepared features and reconstruct fresh trainable TIGER and frozen SASRec."""
    paths = paths_for(config)
    root = paths["output_root"]
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    require(verify_files(config, paths) == manifest["input_sha256"], "Pilot input files changed")
    for name, digest in manifest["output_sha256"].items():
        require(sha256_file(root / "inputs" / name) == digest, f"Prepared output changed: {name}")
    dm, model, teacher, tokens = build_base(config, paths)
    require(mapping_digest(dm.id2item) == manifest["ordered_id2item_sha256"] and
            mapping_digest(dm.id2user) == manifest["ordered_id2user_sha256"], "Unexpected ID ordering")
    current = split_diagnostics(dm)
    require(current == manifest["splits"], "History, eligibility or sample order changed")
    table = pd.read_parquet(root / "inputs/item_features.parquet")
    require(table.raw_item_id.tolist() == dm.id2item[1:] and
            np.array_equal(table.item_id, np.arange(1, dm.item_vocab_size)), "Feature order mismatch")
    vectors = torch.from_numpy(np.load(root / "inputs/rqvae_vectors.npy", allow_pickle=False))
    return Inputs(dm, model, teacher, tokens,
                  torch.tensor(np.r_[np.float32(0), table.novelty], dtype=torch.float32),
                  torch.cat([torch.zeros_like(vectors[:1]), vectors]),
                  torch.tensor(np.r_[False, table["tail"]], dtype=torch.bool), sha256_file(manifest_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(read_json(args.config))
    print(json.dumps({key: manifest[key] for key in
                      ("catalog_items", "train_journal_rows", "tail_cohorts", "splits", "cpu_prepare_s")}, indent=2))
