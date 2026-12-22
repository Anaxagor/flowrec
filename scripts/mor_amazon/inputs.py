"""Authenticate and prepare the two Amazon LOO benchmark inputs."""
import argparse
import gc
import json
import shutil
import subprocess
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import yaml

from flowrec.data.datamodule import AmazonReviewDataConfig, AmazonReviewDataModule
from flowrec.models.gpt2 import GPT2RecModel
from flowrec.models.sasrec import SASRec, SASRecConfig
from scripts.beauty_conditional.inputs import (
    ROOT, Inputs, catalog_features, examples_by_split, mapping_digest, read_json,
    prepare_archived_tiger, reconstruct, require, sha256_file, split_diagnostics,
)
from scripts.run_tiger import build_data_config, build_model

DEFAULT_ROOT = ROOT / "artifacts/mor_amazon_full_20261205"
ARCHIVE = ROOT.parent / "flowrec_github_main_review"
RAW = ROOT.parent / "results/direct_reward_local_inputs_20261103"
EXPECTED = {"beauty": (22363, 12101, 131413), "instruments": (22636, 8556, 116989)}
EXPECTED_REPEATS = {"beauty": {}, "instruments": {"train": 7555, "validation": 1263, "test": 833}}
STAGES = {"tiger": "sft-finetuned", "gpt2": "sft-finetuned", "sasrec": "initial"}


def copy_sources(dest, dataset, archive, raw):
    recipe = Path("configs/exp2-tuned-params/dataset_amazon.yaml")
    mapping = {"dataset_amazon.yaml": recipe}
    sids = Path("datasets/semantic_ids/exp2-tuned-params") / dataset
    mapping["semantic_ids.json"] = sids / "semantic_ids.json"
    for filename in ("semantic_ids.json", "model.pt", "config.json"):
        mapping["rqvae/" + filename] = sids / "rqvae" / filename
    expected = {}
    for model, stage in STAGES.items():
        folder = Path("checkpoints/exp2/loo_split") / stage / model / dataset
        provenance = read_json(archive / folder / "provenance.json")
        for key, value in dict(stage=stage, model=model, dataset=dataset, split="loo_split",
                               checkpoint=str(folder / "best.pt")).items():
            require(provenance[key] == value, f"Unexpected {dataset}/{model} {key}")
        for name, digest in {"best.pt": provenance["sha256"], **provenance["metadata_sha256"]}.items():
            expected[f"{model}/{name}"] = digest
            mapping[f"{model}/{name}"] = folder / name
        mapping[f"{model}/provenance.json"] = folder / "provenance.json"
    # Check every archive file against its tracked Git blob, even if the working tree is dirty elsewhere.
    # Use posix_spawn even after PyTorch has initialized OpenMP for a previous dataset.
    git = [shutil.which("git"), "-C", str(archive)]
    oid = subprocess.check_output([*git, "rev-parse", "HEAD"], close_fds=False, text=True).strip()
    for name, path in mapping.items():
        blob = subprocess.check_output([*git, "rev-parse", f"{oid}:{path}"], close_fds=False)
        require(subprocess.check_output([*git, "hash-object", "--no-filters", str(path)], close_fds=False) == blob,
                f"Archive working copy differs from {oid}:{path}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive / path, target)
        if name in expected:
            require(sha256_file(target) == expected[name], f"Provenance mismatch: {name}")
    recipe = yaml.safe_load((dest / "dataset_amazon.yaml").read_text())
    remote = read_json(raw / "source_manifest.json")
    files = {f["path"]: f for f in remote["files"]}
    for key in ("reviews_path", "metadata_path"):
        path = recipe["datasets"][dataset][key]
        name = "raw/" + Path(path).name
        target = dest / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(raw / "bundle" / path, target)
        require(sha256_file(target) == files[path]["sha256"], f"Raw source hash differs: {path}")
        mapping[name] = str(Path(remote["source_root"]) / path)
    return dict(archive_commit=oid, source_paths={k: str(v) for k, v in mapping.items()},
                raw_source_manifest_sha256=sha256_file(raw / "source_manifest.json"))


def data_module(dest, dataset, model):
    recipe = yaml.safe_load((dest / "dataset_amazon.yaml").read_text())
    entry = recipe["datasets"][dataset]
    paths = {k: str(dest / "raw" / Path(entry[k]).name) for k in ("reviews_path", "metadata_path")}
    if model == "tiger":
        source = dest / "tiger/run_config.json"
        run = read_json(source)
        require(all(run["data"][k] == entry[k] for k in paths), "TIGER raw sources differ")
        run["data"].update(paths, semantic_id_path=str(dest / "semantic_ids.json"))
        cfg = build_data_config(run, config_path=source)
        if cfg.positive_criterion is None and not cfg.use_verified_only:
            # Beauty 2014 stored verified=True on every source row. Making the
            # shared filter explicit must leave the archived TIGER split intact.
            flags = pd.read_parquet(paths["reviews_path"], columns=["verified"])["verified"]
            require(flags.notna().all() and flags.eq(True).all(), "Verified filter changes archived TIGER inputs")
            cfg = replace(cfg, positive_criterion=recipe["positive_criterion"])
    else:
        values = {f.name: recipe[f.name] for f in fields(AmazonReviewDataConfig) if f.name in recipe}
        values.update(entry)
        if model == "sasrec":
            values.update(recipe["sasrec"], **entry.get("sasrec", {}))
        else:
            resolved = read_json(dest / "gpt2/resolved_config.json")
            data = resolved["data"]
            require(all(data[k] == entry[k] for k in paths) and
                    data["semantic_id_path"] == f"datasets/semantic_ids/exp2-tuned-params/{dataset}/semantic_ids.json",
                    "GPT-2 raw sources differ")
            context = data["training_context"]
            require(context == dict(context="dense_window", last_n=None, target_policy="all",
                                    version=1, window_len=20, window_stride=20), "GPT-2 context differs")
            values.update(train_example_layout="prefix_target", train_target_policy="all",
                          train_prefix_from_dense=True, semantic_id_path=str(dest / "semantic_ids.json"))
        cfg = AmazonReviewDataConfig(**{**values, **paths})
    require(cfg.positive_criterion == "verified_purchase == True" or cfg.use_verified_only,
            "Missing verified-purchase restriction")
    require((cfg.min_user_interactions, cfg.min_item_interactions, cfg.max_history_len,
             cfg.split_strategy, cfg.deduplicate_consecutive, cfg.filter_cold_items_after_split,
             cfg.offset_semantic_ids_by_one) == (5, 5, 20, "leave_one_out", False, False, True),
            "Wrong Amazon LOO preprocessing")
    if model != "sasrec":
        require(cfg.train_example_layout == "prefix_target" and cfg.train_target_policy == "all",
                "Wrong training targets")
    dm = AmazonReviewDataModule(replace(cfg, num_workers=0, persistent_workers=False, pin_memory=False,
                                batch_size=1024, include_raw_in_batch=False))
    dm.setup()
    return dm


def model_from_bundle(dest, dataset, backbone, dm):
    require(backbone in STAGES, f"Unknown backbone: {backbone}")
    folder = dest / backbone
    payload = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    require(payload["model_type"] == backbone, "Checkpoint model type differs")
    if backbone == "sasrec":
        trial = read_json(folder / "best_trial.json")
        state = payload["trainer_state"]
        require(trial["best_epoch"] == state["best_epoch"] and
                abs(state["best_metric"] - trial["best_value_val_ndcg10"]) < 1e-10,
                "SASRec best-trial receipt mismatch")
        model = SASRec(SASRecConfig(**payload["model_config"]))
        require(model.cfg.item_vocab_size == dm.item_vocab_size, "SASRec vocabulary mismatch")
        model.requires_grad_(False)
    elif backbone == "tiger":
        source = folder / "run_config.json"
        model = prepare_archived_tiger(build_model(read_json(source), dm, config_path=source))
    else:
        resolved = read_json(folder / "resolved_config.json")
        model_cfg = resolved["model"]
        model = GPT2RecModel(**resolved["model_profile"]["model"], sem_id_len=dm.sid_len,
                             semantic_id_mapping=dm.semantic_ids, num_beams=model_cfg["num_beams"],
                             num_return_sequences=model_cfg["num_return_sequences"],
                             fast_greedy_generation=model_cfg["fast_greedy_generation"])
        cfg = model.config
        require((cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_inner, cfg.max_position_embeddings,
                 cfg.tie_word_embeddings) == (4, 256, 8, 768 if dataset == "beauty" else 1024, 85, False),
                "Incorrect GPT-2 architecture")
        require(model.config_dict() == model_cfg and resolved["optimizer"]["lr"] == 3e-5,
                "Resolved GPT-2 configuration mismatch")
    if backbone != "sasrec":
        require(model.config_dict() == payload["model_config"] and
                torch.equal(model.item_semantic_ids, payload["model_state_dict"]["item_semantic_ids"]),
                f"{backbone} architecture or ordered semantic IDs mismatch")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval()


def verify_bundle(dest):
    manifest = read_json(dest / "manifest.json")
    for filename, digest in manifest["sha256"].items():
        require(sha256_file(dest / filename) == digest, f"Input checksum mismatch: {filename}")
    return manifest


def prepare_dataset(dataset, root=DEFAULT_ROOT, archive=ARCHIVE, raw=RAW):
    parent = Path(root).resolve() / "inputs"
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / dataset
    if final.exists():
        return verify_bundle(final)
    with TemporaryDirectory(dir=parent, prefix=f".{dataset}-") as tmp:
        dest = Path(tmp) / "bundle"
        dest.mkdir()
        sources = copy_sources(dest, dataset, Path(archive).resolve(), Path(raw).resolve())
        teacher_dm = data_module(dest, dataset, "sasrec")
        model_from_bundle(dest, dataset, "sasrec", teacher_dm)
        summary = read_json(dest / "sasrec/training_summary.json")
        teacher_counts = dict(num_users=teacher_dm.num_users, item_vocab_size=teacher_dm.item_vocab_size,
                              num_interactions=len(teacher_dm.interactions),
                              num_train_examples=len(teacher_dm.train_dataset),
                              num_val_examples=len(teacher_dm.val_dataset), num_test_examples=len(teacher_dm.test_dataset))
        require(all(all(r["dataset"][k] == v for k, v in teacher_counts.items()) for r in summary["runs"]),
                "SASRec split reconstruction differs from its sidecars")
        items, users = list(teacher_dm.id2item), list(teacher_dm.id2user)
        del teacher_dm
        gc.collect()
        gpt_dm = data_module(dest, dataset, "gpt2")
        require(gpt_dm.id2item == items and gpt_dm.id2user == users, "GPT-2/SASRec raw ID mappings differ")
        model_from_bundle(dest, dataset, "gpt2", gpt_dm)
        gpt_splits = split_diagnostics(gpt_dm)
        del gpt_dm
        gc.collect()
        dm = data_module(dest, dataset, "tiger")
        model_from_bundle(dest, dataset, "tiger", dm)
        require(dm.id2item == items and dm.id2user == users, "TIGER/SASRec raw ID mappings differ")
        splits = split_diagnostics(dm)
        nuser, nitem, ntrain = EXPECTED[dataset]
        require((dm.num_users, dm.num_items, len(dm.train_dataset), len(dm.val_dataset), len(dm.test_dataset)) ==
                (nuser, nitem, ntrain, nuser, nuser), f"Unexpected {dataset} counts")
        require(all(gpt_splits[k] == splits[k] for k in ("validation", "test")), "GPT-2 held-out rows differ")
        tokens = torch.tensor([dm.semantic_ids[i] for i in items[1:]], dtype=torch.long)
        require(tokens.shape == (nitem, 4) and tokens.unique(dim=0).size(0) == nitem and
                tokens.min() == 1 and tokens.max() == 1024, "Invalid semantic catalog")
        rq = {f"rqvae_{key}": dest / "rqvae" / name for key, name in
              [("ids", "semantic_ids.json"), ("model", "model.pt"), ("config", "config.json")]}
        vectors = torch.nn.functional.normalize(reconstruct(rq, tokens, dm), dim=-1)
        require(vectors.shape == (nitem, 384) and torch.allclose(vectors.norm(dim=-1), torch.ones(nitem), atol=1e-6),
                "Invalid normalized RQ-VAE vectors")
        np.save(dest / "rqvae_vectors.npy", vectors.numpy(), allow_pickle=False)
        table, cohorts = catalog_features(dm)
        table.to_parquet(dest / "item_features.parquet", index=False)
        (dest / "id_maps.json").write_text(json.dumps(dict(id2item=items, id2user=users)))
        for split, frame in examples_by_split(dm).items():
            frame.to_parquet(dest / f"{split}.parquet", index=False)
        violations = {k: v["targets_in_history"] for k, v in splits.items() if v["targets_in_history"]}
        require(violations == EXPECTED_REPEATS[dataset], "Observed-history target counts differ from the approved protocol")
        manifest = dict(schema=1, dataset=dataset, splits=splits, archived_gpt2_dense_context=gpt_splits,
                        ordered_id2item_sha256=mapping_digest(items), ordered_id2user_sha256=mapping_digest(users),
                        catalog_items=nitem, tail_cohorts=cohorts, eligibility_violations=violations,
                        eligible_for_training=True, **sources,
                        exclude_observed_history=True,
                        repeated_train_gold="Replace ineligible gold atom with a second uniform eligible draw; include its mass in log_q.",
                        repeated_heldout_gold="Retain rows and histories; identical eligible serving support, zero target hit/DCG.",
                        teacher_mapping="Exact ordered list equality on three independently reconstructed datamodules; "
                                        "SASRec stores no raw ASIN list. Both generators additionally match checkpoint SID rows.",
                        benchmark_train_context="Shared prefix_target/all. Archived GPT-2 used dense-window-derived prefixes.",
                        rqvae_vectors="Decoder of the sum of residual codebook levels 0..2, L2-normalized per item.",
                        sha256={str(p.relative_to(dest)): sha256_file(p) for p in sorted(dest.rglob("*")) if p.is_file()})
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        dest.rename(final)
    return manifest


def load_inputs(dataset, backbone, root=DEFAULT_ROOT, *, require_eligible=True):
    """Return a pilot-compatible Inputs instance from a portable, checksum-verified bundle."""
    require(dataset in EXPECTED and backbone in {"tiger", "gpt2"}, "Unknown dataset/backbone")
    dest = Path(root).resolve() / "inputs" / dataset
    manifest = verify_bundle(dest)
    require(manifest["dataset"] == dataset and manifest["schema"] == 1, "Wrong bundle identity")
    if require_eligible:
        require(manifest["eligible_for_training"], f"{dataset} gold targets occur in excluded history: "
                f"{manifest['eligibility_violations']}")
    dm = data_module(dest, dataset, "tiger")
    require(split_diagnostics(dm) == manifest["splits"], "Recomputed split rows differ")
    model = model_from_bundle(dest, dataset, backbone, dm)
    teacher = model_from_bundle(dest, dataset, "sasrec", dm)
    table = pd.read_parquet(dest / "item_features.parquet")
    maps = read_json(dest / "id_maps.json")
    require(dm.id2item == maps["id2item"] and dm.id2user == maps["id2user"] and
            table.raw_item_id.tolist() == dm.id2item[1:], "Feature/catalog order mismatch")
    tokens = torch.tensor([dm.semantic_ids[i] for i in dm.id2item[1:]], dtype=torch.long)
    vectors = torch.from_numpy(np.load(dest / "rqvae_vectors.npy", allow_pickle=False))
    return Inputs(dm, model, teacher, tokens, torch.tensor(np.r_[0., table.novelty], dtype=torch.float32),
                  torch.cat([torch.zeros_like(vectors[:1]), vectors]), torch.tensor(np.r_[False, table["tail"]]),
                  sha256_file(dest / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *EXPECTED], default="all")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    for name in EXPECTED if args.dataset == "all" else [args.dataset]:
        receipt = prepare_dataset(name, args.root, args.archive, args.raw)
        print(json.dumps({k: receipt[k] for k in ("dataset", "catalog_items", "eligible_for_training",
                                                  "eligibility_violations")}), flush=True)
