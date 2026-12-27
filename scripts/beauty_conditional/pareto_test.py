"""Evaluate frozen Beauty runs, one native test generation pass per point."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from flowrec.evaluation.mogfn_metrics import CatalogMetrics
from flowrec.evaluation.topk_recommendations import TopKRecommendationWriter, sha256_file
from scripts.beauty_conditional import classic_full
from scripts.beauty_conditional.evaluate import SIDTrie, decode, hypervolume
from scripts.beauty_conditional.inputs import require
from scripts.beauty_conditional.omega_heads import MultiHeadTiger
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.train import ConditionalTiger, _move, _write
from scripts.mor_amazon.inputs import load_inputs
from scripts.mor_amazon.train import _lock, select_epoch


def read(path):
    return json.loads(path.read_text())


def classic_selector(cfg):
    if cfg["selection_rule"] == classic_full.CONSTRAINED_RULE:
        require(cfg["monitor"] == classic_full.MONITOR and cfg["accuracy_floor"] in (.95, .98),
                "Invalid constrained HV selector")
        floor = classic_full.floor_for_weight(cfg["accuracy_floor"], cfg.get("fixed_omega"))
        return lambda history: classic_full.select_epoch(history, floor=floor)
    # Respect the criterion recorded at training time for previous NDCG runs.
    if cfg["monitor"] == "val/mean_ndcg@5" and cfg["selection_rule"] == "max_mean_ndcg5_then_earliest":
        return lambda history: max(history, key=lambda row: (row["ndcg5"], -row["epoch"]))
    if cfg["monitor"] == classic_full.MONITOR and cfg["selection_rule"] == classic_full.SELECTION_RULE:
        return classic_full.select_epoch
    raise ValueError("Inconsistent or unknown validation criterion")


def verify_export(path, provenance):
    receipt = path.with_suffix(".parquet.manifest.json")
    if not (path.is_file() and receipt.is_file()):
        raise ValueError(f"Incomplete recommendation export in {path.parent}")
    existing = read(receipt)
    if any(k not in existing or existing[k] != v for k, v in provenance.items()):
        raise ValueError(f"Different recommendation provenance in {path.parent}")
    digest = sha256_file(path)
    if existing.get("rec_sha256") != digest:
        raise ValueError(f"Recommendation checksum mismatch: {path}")
    return digest


def inference_sources(cfg):
    """Match the scoring code captured during training before generating or reusing any points."""
    names = [
        "flowrec/models/tiger.py",
        "scripts/beauty_conditional/inputs.py",
        "scripts/mor_amazon/inputs.py",
    ]
    if cfg.get("loss"):
        names.extend(["scripts/beauty_conditional/evaluate.py", "flowrec/models/sid_beam.py",
                      "scripts/beauty_conditional/pareto_test.py"])
    if cfg["conditional"]:
        names.append("scripts/beauty_conditional/rt_model.py")
    root = Path(__file__).resolve().parents[2]
    if cfg.get("protocol_version") == "mogfn-eligible-v2":
        names += ["flowrec/evaluation/sid_decoding.py", "flowrec/evaluation/pareto.py",
                  "flowrec/evaluation/mogfn_metrics.py", "flowrec/ft_methods/mogfn/conditioning.py"]
    actual = {name: sha256_file(root / name) for name in names}
    for name, digest in actual.items():
        if cfg.get("source", {}).get(name) != digest:
            raise ValueError(f"Inference code differs from the training snapshot: {name}")
    return actual


def planned_runs(base, bundle, training=None):
    groups = (
        (training,)
        if training
        else (
            "training-2048",
            "training-classic",
            "training-fixed-42/omega-0",
            "training-fixed-42/omega-1",
            "training-heads-42",
            "training-linear-42",
            "training",
        )
    )
    for group in groups:
        directory = base / group
        config = directory / "config.json"
        cfg = read(config)
        config_digest = sha256_file(config)
        historical = cfg.get("historical_beam", False)
        loss_key = cfg.get("loss")
        if loss_key:
            require(not historical and cfg["selection_rule"] == classic_full.CONSTRAINED_RULE
                    and cfg["generation_exclude_seen_items"] and cfg["exclude_history"]
                    and cfg["beam_width"] >= cfg["num_return_sequences"] >= 10
                    and cfg["test_beam_width"] >= cfg["test_num_return_sequences"] == 20,
                    f"Inconsistent single-loss protocol in {config}")
            require(all(cell[1] == loss_key for cell in cfg["cells"]), "Mixed losses in one queue")
            reference = read(directory / "initial/validation-0.json")
            require(reference["input_manifest_sha256"] == bundle and reference["split"] == "validation"
                    and reference["num_beams"] == cfg["beam_width"]
                    and reference["num_return_sequences"] == cfg["num_return_sequences"]
                    and reference["beam_normalization"] == "eligible_children"
                    and reference["users"] == cfg["validation_rows"]
                    and reference["checkpoint"] == "SFT-" + bundle, "Mismatched SFT reference")
        if historical:
            require(
                training and cfg["test_beam_width"] == 20 and not cfg["generation_exclude_seen_items"],
                f"Historical test requires beam 20 with seen items allowed in {config}",
            )
            require(
                cfg["monitor"] == "val/mean_ndcg@5", f"Unexpected historical validation metric in {config}"
            )
        select = classic_selector(cfg) if training else select_epoch
        if training:
            if cfg.get("partition"):
                raise ValueError("A split-validation pilot cannot be evaluated as a full training run")
            sources = inference_sources(cfg)
            ranked = cfg.get("reward") == "inverse_rank"
            fixed = cfg.get("fixed_omega")
            pilot = cfg.get("mlp_pilot")
            if pilot:
                require(pilot in ("control", "detach") and fixed is None, f"Invalid MLP pilot in {config}")
                require(
                    cfg["architecture"] == dict(injection="output_concat", encoding="raw"),
                    f"Unexpected pilot architecture in {config}",
                )
                require(
                    cfg["monitor"] == "val/mean_ndcg@5" and cfg["tau"] == 8,
                    f"Wrong pilot selection protocol in {config}",
                )
                require(
                    cfg["sampler"] == "sasrec_curriculum" and cfg["reward"] == "(S^w V^(1-w))^8",
                    f"Unexpected pilot reward or sampler in {config}",
                )
            sft_only = loss_key == "sft"
            if sft_only:
                require(not cfg["conditional"] and not cfg["architecture"] and fixed is None
                        and cfg["objective"] == "SFT" and cfg["cells"] == [[None, "sft"]]
                        and cfg["sampler"] == "gold" and cfg["num_negative_samples"] == 0
                        and cfg["reward"] is None and cfg["rho"] is None, "Invalid SFT control")
            elif ranked:
                require(
                    fixed is None and not cfg["conditional"] and not historical,
                    f"Rank rewards require unconditional Beam-10 training in {config}",
                )
                require(
                    cfg["architecture"] == {} and cfg["tau"] is None,
                    f"Rank rewards have no conditioner or exponent in {config}",
                )
                require(
                    cfg["cache"]["identity"]["bundle"] == bundle,
                    f"Rank cache belongs to a different dataset in {config}",
                )
            elif fixed is not None:
                require(
                    not cfg["conditional"] and 0 <= fixed <= 1 and cfg["omega_train"] == fixed,
                    f"Invalid fixed reward weight in {config}",
                )
                require(
                    cfg["architecture"] == dict(fixed_omega=fixed),
                    f"Unexpected fixed architecture in {config}",
                )
                require(
                    cfg["cells"] == [list(cell) for cell in classic_full.classic_cells(loss_key)],
                    f"Unexpected fixed training cells in {config}",
                )
                require(
                    cfg["tau"] == 8 and cfg["reward"] == "(S^w V^(1-w))^8",
                    f"Unexpected fixed reward in {config}",
                )
            else:
                require(cfg["conditional"], f"Expected a conditional model in {config}")
            require(
                cfg["group_size"] == (1 if sft_only else 1 + cfg["auxiliary_draws"] if cfg.get("sampler") in ("policy", "target") else 4) and cfg["include_positive"], f"Unexpected training group in {config}"
            )
            if sft_only:
                require(not cfg.get("section5") and cfg["calibration_batches"] == 0, "SFT with auxiliary")
            elif cfg.get("section5"):
                iid = cfg["sampler"] in ("policy", "target")
                gold = cfg["include_positive_in_auxiliary"]
                require(loss_key and cfg["conditional"] and cfg["tau"] == 8
                        and cfg["cells"] == [["F1", loss_key]]
                        and cfg["reward"] == "(S^w V^(1-w))^8"
                        and (cfg["auxiliary_draws"] > 0 if iid else cfg["auxiliary_draws"] == (4 if gold else 3))
                        and cfg["gold_role"] == ("sft_and_aux" if gold else "sft_only")
                        and cfg["replacement"] == iid
                        and ((cfg["sampler"] == "policy" and not gold and 0 <= cfg["exploration_epsilon"] <= 1)
                             or (cfg["sampler"] == "target" and not gold and cfg["exploration_epsilon"] is None)
                             or (cfg["sampler"] == "sasrec_curriculum" and cfg["curriculum_steps"] == 650)),
                        f"Unexpected section 5 protocol in {config}")
            elif cfg["sampler"] == "target_iid":
                require(
                    cfg["replacement"] and cfg["auxiliary_draws"] == 3 and cfg["gold_role"] == "sft_only",
                    f"Unexpected auxiliary path sampling in {config}",
                )
                require(
                    cfg["k"] == 10 and cfg["tau_by_reward"] == {"F1": 8.0, "ray": None, "integrated": None},
                    f"Wrong sequential reward parameters in {config}",
                )
                require(
                    any(
                        cfg["cells"] == [list(cell) for cell in cells]
                        for cells in classic_full.sequential_front.STUDIES.values()
                    ),
                    f"Unknown sequential training cells in {config}",
                )
                require(
                    cfg["architecture"] == dict(injection="output_concat", encoding="raw"),
                    f"Unexpected sequential architecture in {config}",
                )
                require(
                    cfg["monitor"] == classic_full.MONITOR,
                    f"Sequential training requires grid HV in {config}",
                )
            else:
                require(cfg["sampler"] == "sasrec_curriculum", f"Unexpected sampler in {config}")
                require(
                    not cfg["replacement"] and cfg["curriculum_steps"] == 650,
                    f"Wrong curriculum protocol in {config}",
                )
                if cfg["cells"] == [list(cell) for cell in classic_full.LINEAR_CELLS]:
                    require(
                        cfg["tau"] == 8 and cfg["reward"] == "(w*S+(1-w)*V)^8",
                        f"Invalid linear reward in {config}",
                    )
                elif ranked:
                    require(
                        cfg["cells"] == [list(cell) for cell in classic_full.RANK_CELLS],
                        f"Unexpected rank training cells in {config}",
                    )
                elif cfg.get("group_prefix_length") == 1:
                    require(
                        cfg["cells"] == [list(cell) for cell in classic_full.HIERARCHICAL_CELLS],
                        f"Unexpected hierarchical training cells in {config}",
                    )
                    require(
                        cfg["tau"] == 8 and not historical,
                        f"Wrong hierarchical evaluation protocol in {config}",
                    )
                elif cfg.get("reward_pair"):
                    pair = cfg["reward_pair"]
                    require(
                        historical
                        and cfg["conditional"]
                        and pair in classic_full.PAIRS
                        and cfg["tau"] == 8,
                        f"Unknown reward pair or protocol in {config}",
                    )
                    require(
                        cfg["cells"] == [[pair, method] for _, method in classic_full.CELLS],
                        f"Unexpected reward-pair training cells in {config}",
                    )
                    require(
                        cfg["reward"] == "(left^w right^(1-w))^8",
                        f"Unknown reward-pair formula in {config}",
                    )
                else:
                    expected = (
                        [["F1", "prefix_ce"]] if pilot else [list(cell) for cell in classic_full.classic_cells(loss_key)]
                    )
                    require(cfg["cells"] == expected, f"Unexpected classic training cells in {config}")
            require(cfg["improvement"] == 0, f"Wrong improvement threshold in {config}")
            require(
                cfg["seeds"] == ([42] if pilot else list(classic_full.SEEDS)),
                f"Unexpected seed set in {config}",
            )
            require(
                cfg["omega_validation"]
                == ([None] if sft_only or fixed is not None or ranked else list(classic_full.GRID)),
                f"Unexpected validation weights in {config}",
            )
        require(
            not cfg["smoke"] and cfg["dataset"] == "beauty" and cfg["backbone"] == "tiger",
            f"Expected a full Beauty TIGER run in {config}",
        )
        require(
            cfg["normalization"] == "eligible_children" and (loss_key or cfg["beam_width"] == (5 if historical else 10)),
            f"Unexpected decoding protocol in {config}",
        )
        require(
            cfg["train_rows"] == 131413 and cfg["validation_rows"] == 22363,
            f"Incomplete train or validation rows in {config}",
        )
        require(
            (cfg.get("input_manifest") or cfg["cache"]["identity"]["bundle"]) == bundle,
            f"Input bundle mismatch in {config}",
        )
        for seed in cfg["seeds"]:
            for reward, loss in cfg["cells"]:
                name = f"{reward}_{loss}" if reward else "sft"
                d = directory / f"seed-{seed}" / name
                result = read(d / "result.json")
                meta, best = result["meta"], result["best"]
                require(
                    (meta["reward"], meta["method"], meta["seed"]) == (reward, loss, seed),
                    f"Run identity mismatch in {d}",
                )
                require(meta["config"] == config_digest, f"Training config checksum mismatch in {d}")
                history = read(d / "history.json")
                if loss_key:
                    for epoch in history:
                        val = epoch["validation"]
                        ratios = classic_full.relative_accuracy(val, reference["ndcg"])
                        require(epoch["accuracy_ratio"] == ratios[-1] and epoch["ratios_to_sft"] == ratios,
                                f"Incorrect SFT reference ratios in {d}")
                        pts = val.get("points", [val])
                        if cfg.get("protocol_version") == "mogfn-eligible-v2":
                            tails = [p["tail_ndcg"] for p in pts if p["tail_ndcg"] is not None]
                            require(epoch["beam_tail_ndcg"] == (sum(tails)/len(tails) if tails else None),
                                    "Validation Tail NDCG mismatch")
                            require(all(p["num_beams"] == cfg["beam_width"] and
                                        p["num_return_sequences"] == cfg["num_return_sequences"] and
                                        p["beam_normalization"] == "eligible_children" and
                                        p["history_policy"] == "exclude_observed_history" and
                                        p["split"] == "validation" for p in pts), "Mixed validation protocol")
                        hv = hypervolume([(r["ndcg"], r["novelty"]) for r in pts])
                        require(epoch["beam_hv"] == hv and val["beam_hv"] == hv, "Validation HV mismatch")
                require(
                    best == select(history),
                    f"Best epoch does not match the validation criterion in {d}",
                )
                if best is None:
                    require(result.get("status") == "no_feasible_checkpoint" and not (d / "best.pt").exists(),
                            f"Inconsistent infeasible result in {d}")
                    print("no_feasible_checkpoint", d)
                    continue
                checkpoint = d / "best.pt"
                digest = sha256_file(checkpoint)
                val = best["validation"]
                require(digest == val["checkpoint"], f"Selected checkpoint checksum mismatch in {d}")
                points = val.get("points", [val])
                grid = cfg.get("omega_validation", [None])
                require([p["omega"] for p in points] == grid, f"Validation grid mismatch in {d}")
                if "head_anchors" in meta:
                    require(
                        meta["head_anchors"] == cfg["head_anchors"] == grid,
                        f"Head anchors differ from the grid in {d}",
                    )
                    interp = read(d / "interpolation.json")
                    require(
                        interp["epoch"] == best["epoch"], f"Interpolation uses a different epoch in {d}"
                    )
                    require(
                        [p["omega"] for p in interp["points"]]
                        == [(a + b) / 2 for a, b in zip(grid, grid[1:])],
                        f"Unexpected interpolation weights in {d}",
                    )
                    points = points + interp["points"]
                for p in points:
                    if loss_key:
                        require(p["num_beams"] == cfg["beam_width"] and p["users"] == cfg["validation_rows"]
                                and p["num_return_sequences"] == cfg["num_return_sequences"]
                                and p["history_policy"] == "exclude_observed_history",
                                "Mismatched selection decoder")
                    if historical:
                        require(
                            p["num_beams"] == 5 and not p["exclude_seen_items"],
                            f"Historical validation requires beam 5 with seen items allowed in {d}",
                        )
                    require(
                        p["split"] == "validation" and p["checkpoint"] == digest,
                        f"Validation point belongs to a different checkpoint or split in {d}",
                    )
                    require(
                        p["input_manifest_sha256"] == bundle
                        and p["beam_normalization"] == "eligible_children",
                        f"Validation inputs or beam normalization differ in {d}",
                    )
                key = str(d.relative_to(base))
                info = dict(
                    run=key,
                    config_sha256=meta["config"],
                    checkpoint_sha256=digest,
                    seed=seed,
                    input_manifest_sha256=bundle,
                    method=loss,
                    reward=reward,
                    train_batch=cfg["batch_size"],
                    best_epoch=best["epoch"],
                    epochs=result["epochs"], training_steps=result.get("steps"),
                    lambda_aux=result["lambda_aux"],
                    val_hv=val["beam_hv"],
                    selection_grid=grid,
                    heads=meta.get("head_anchors"),
                    split="test",
                    num_beams=10,
                    num_return_sequences=10,
                    exclude_seen_items=True,
                    constrain_valid_sequences=True,
                    beam_normalization="eligible_children",
                    checkpoint_path=str(checkpoint),
                    config_path=str(config),
                )
                if training:
                    info["inference_sha256"] = sources
                    if loss_key:
                        info.update(num_beams=cfg["test_beam_width"], num_return_sequences=cfg["test_num_return_sequences"],
                                    accuracy_floor=cfg["accuracy_floor"], decoder="eligible_trie")
                    if "ablation" in cfg:
                        require(
                            historical and cfg["ablation"] in classic_full.ABLATIONS,
                            f"Unknown ablation or beam protocol in {d}",
                        )
                        require(
                            cfg["architecture"] == dict(injection="output_concat", encoding="raw"),
                            f"Unexpected ablation architecture in {d}",
                        )
                        require(
                            reward == "F1" and cfg["tau"] == 8 and cfg["conditional"],
                            f"Wrong ablation reward in {d}",
                        )
                        info["ablation"] = cfg["ablation"]
                    if historical:
                        info.update(
                            num_beams=20,
                            num_return_sequences=20,
                            exclude_seen_items=False,
                            validation_beams=5,
                            monitor=cfg["monitor"],
                        )
                    if pilot:
                        info["mlp_pilot"] = pilot
                    if fixed is not None:
                        info["fixed_omega"] = fixed
                    require(
                        cfg.get("architecture") == meta.get("architecture"),
                        f"Training and checkpoint architectures differ in {d}",
                    )
                    tau = cfg["tau_by_reward"][reward] if "tau_by_reward" in cfg else cfg["tau"]
                    info.update(
                        architecture=meta.get("architecture"),
                        tau=tau,
                        sampler=cfg["sampler"],
                        val_mean_ndcg5=val["ndcg5"],
                    )
                yield checkpoint, meta, info, points


def restore(inputs, checkpoint, meta, info, device):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    require(
        state["meta"] == meta and state["epoch"] == info["best_epoch"],
        f"Checkpoint metadata or epoch mismatch in {checkpoint}",
    )
    require(state["lambda_aux"] == info["lambda_aux"], f"Auxiliary weight mismatch in {checkpoint}")
    if info["heads"]:
        model = MultiHeadTiger(inputs.model, len(info["heads"]))
    elif info["selection_grid"] != [None]:
        model = RTConditionalTiger(inputs.model, **meta.get("architecture", {}))
    else:
        model = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False)
    model.load_state_dict(state["model"], strict=True)
    require(
        torch.equal(model.item_semantic_ids, inputs.model.item_semantic_ids),
        f"Semantic IDs differ from the input catalog in {checkpoint}",
    )
    if info["selection_grid"] == [None]:
        model = model.base
    return model.eval().to(device)


class TestMetrics:
    def __init__(self, dataset):
        test = pd.read_parquet(dataset / "test.parquet")
        self.users = test.raw_user_id.astype(str).to_numpy()
        self.target = test.target_item_id.to_numpy()
        self.history = np.zeros((len(test), 20), dtype=np.int64)
        for i, row in enumerate(test.history_item_ids):
            self.history[i, : len(row[-20:])] = row[-20:]
        f = pd.read_parquet(dataset / "item_features.parquet").sort_values("item_id")
        require(np.array_equal(f.item_id, np.arange(1, len(f) + 1)), "Catalog item IDs are out of order")
        self.n = len(f)
        self.novelty = np.r_[0.0, f.novelty.to_numpy(dtype=float)]
        self.pop = np.r_[0.0, f.pop_train.to_numpy()]
        self.tail = np.r_[False, f["tail"].to_numpy()][self.target]

    def read_top(self, path, width=10, *, exclude_seen=False):
        rec = pd.read_parquet(path, columns=["user_id", "rank", "item_id", "in_history"])
        require(len(rec) == width * len(self.users), "Incomplete test recommendations")
        if width == 10 or exclude_seen:
            require(not rec.in_history.any(), "Unexpected seen items in top 10")
        wide = rec.pivot(index="user_id", columns="rank", values="item_id")
        require(
            len(wide) == len(self.users) and list(wide.columns) == list(range(1, width + 1)),
            "User or rank count mismatch",
        )
        top = wide.loc[self.users].to_numpy(dtype=np.int64)
        if exclude_seen:
            require(not (top[:,:,None] == self.history[:,None,:]).any(), "Seen item in test output")
        return top

    def score(self, top):
        require(
            top.shape in ((len(self.users), 10), (len(self.users), 20))
            and 1 <= top.min()
            and top.max() <= self.n,
            "Invalid recommendation shape or item ID",
        )
        require((np.diff(np.sort(top, axis=1), axis=1) > 0).all(), "Duplicate recommendations")
        if top.shape[1] == 10:
            require(not (top[:, :, None] == self.history[:, None, :]).any(), "Seen item in test output")
        scores = {}
        for k in (5, 10, 20) if top.shape[1] == 20 else (5, 10):
            a = top[:, :k]
            hit = a == self.target[:, None]
            ndcg = (hit / np.log2(np.arange(2, k + 2))).sum(axis=1)
            scores.update(
                {
                    f"{name}{k}": float(value)
                    for name, value in {
                        "ndcg": ndcg.mean(),
                        "hr": hit.any(1).mean(),
                        "tail_ndcg": ndcg[self.tail].mean(),
                        "novelty": self.novelty[a].mean(),
                        "arp": self.pop[a].mean(),
                        "coverage": np.unique(a).size / self.n,
                    }.items()
                }
            )
        scores["hv"] = scores["ndcg10"] * scores["novelty10"]
        return scores


def fixed_fronts(rows):
    """Combine five independently trained specialists, never average their singleton areas."""
    groups = {}
    fields = ("seed", "method", "input_manifest_sha256", "sampler", "reward", "tau",
              "num_beams", "num_return_sequences", "exclude_seen_items", "beam_normalization", "accuracy_floor")
    for row in rows:
        key = tuple(row.get(field) for field in fields)
        groups.setdefault(key, []).append(row)
    result = []
    for key, group in groups.items():
        group.sort(key=lambda r: r["fixed_omega"])
        require([r["fixed_omega"] for r in group] == list(classic_full.GRID),
                f"Incomplete or duplicate Fixed weights: {key}")
        result.append(dict(zip(fields, key), run="fixed", runs=[r["run"] for r in group],
                           checkpoints=[r["checkpoint_sha256"] for r in group],
                           training_epochs=sum(r["epochs"] for r in group) if all("epochs" in r for r in group) else None,
                           training_steps=sum(r["training_steps"] for r in group) if all(r.get("training_steps") for r in group) else None,
                           grid_hv=hypervolume([(r["ndcg10"], r["novelty10"]) for r in group])))
    return result


@torch.inference_mode()
def generate_top(model, batch, trie, tokens, info):
    if info.get("decoder") == "eligible_trie":
        options = dict(decoder="beam", num_beams=info["num_beams"],
                       num_return_sequences=info["num_return_sequences"])
        if info["selection_grid"] == [None]:
            items, _ = decode(model, batch, trie, **options)
        else:
            items, _ = model.decode(batch, trie, **options)
        return tokens[items - 1]
    return model.generate(batch, num_beams=info["num_beams"],
                          num_return_sequences=info["num_return_sequences"],
                          constrain_valid_sequences=True, exclude_seen_items=info["exclude_seen_items"])


@torch.inference_mode()
def evaluate(args):
    base = args.base.resolve()
    root = args.root or base / "results"
    data = root / "inputs/beauty"
    inputs = load_inputs("beauty", "tiger", root)
    training = args.training or [None]
    runs = [r for directory in training for r in planned_runs(base, inputs.manifest_sha256, directory)]
    require(len({r[0] for r in runs}) == len(runs), "Repeated training directory")
    trie = SIDTrie(inputs.tokens, args.device)
    tokens = inputs.tokens.to(args.device)
    count = sum(len(r[-1]) for r in runs)
    print("verified", len(runs), "checkpoints,", count, "points")
    shared = dict(
        test_sha256=sha256_file(data / "test.parquet"),
        sft_sha256=sha256_file(data / "tiger/best.pt"),
        eval_script_sha256=sha256_file(__file__),
        writer_sha256=sha256_file(
            Path(__file__).resolve().parents[2] / "flowrec/evaluation/topk_recommendations.py"
        ),
    )
    evaluator = TestMetrics(data)
    raw = inputs.dm.test_dataloader()
    batches = [
        _move(b, args.device)
        for b in DataLoader(
            raw.dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=raw.collate_fn
        )
    ]
    require(len(raw.dataset) == len(evaluator.users) == 22363, "Wrong test split size")
    metrics = CatalogMetrics(inputs, batches, evaluator.users, args.device)
    results = []
    fronts = []
    for path, meta, info, points in runs:
        model = restore(inputs, path, meta, info, args.device)
        for validation in points:
            start = time.monotonic()
            omega = validation["omega"]
            tag = info["run"] + ("" if omega is None else f"/w-{omega:g}")
            directory = args.recommendations_output / tag
            directory.mkdir(parents=True, exist_ok=True)
            out = directory / "recommendations.parquet"
            receipt = out.with_suffix(".parquet.manifest.json")
            provenance = dict(
                info,
                omega=omega,
                batch_size=args.batch_size,
                **shared,
                val_ndcg=validation.get("ndcg"),
                val_novelty=validation.get("novelty"),
            )
            if args.training:
                provenance["val_ndcg5"] = validation["ndcg5"]
            if out.exists() or receipt.exists():
                digest = verify_export(out, provenance)
            else:
                writer = TopKRecommendationWriter(
                    output_path=out,
                    dataset="beauty",
                    model_tag=tag,
                    item_semantic_ids=inputs.tokens,
                    item_id_by_semantic_row=torch.arange(1, len(inputs.tokens) + 1),
                    raw_user_id_by_user_id=inputs.dm.id2user,
                    manifest=provenance,
                )
                try:
                    for batch in batches:
                        b = batch if omega is None else dict(batch, omega=omega)
                        generated = generate_top(model, b, trie, tokens, info)
                        writer.observe(b, generated)
                    digest = writer.finalize()["rec_sha256"]
                except BaseException:
                    writer.abort()
                    raise
            top = evaluator.read_top(out, info["num_return_sequences"], exclude_seen=info["exclude_seen_items"])
            row = dict(provenance, **evaluator.score(top), **metrics.score(top), tag=tag, rec_sha256=digest)
            _write(directory / "point.json", row)
            results.append(row)
            _write(args.recommendations_output / "points.json", results)
            print(
                f"{len(results)}/{count} {tag} ndcg={row['ndcg10']:.6f} cov={row['coverage10']:.5f} "
                f"nov={row['novelty10']:.6f} hv={row['hv']:.6f} {time.monotonic()-start:.2f}s"
            )
        if args.training and "fixed_omega" not in info:
            rows = results[-len(points) :]
            require(
                [r["omega"] for r in rows] == info["selection_grid"], "Test grid differs from validation"
            )
            hv = hypervolume([(r["ndcg10"], r["novelty10"]) for r in rows])
            fronts.append(
                dict(
                    run=info["run"],
                    architecture=info["architecture"],
                    tau=info["tau"],
                    seed=info["seed"],
                    method=info["method"],
                    grid_hv=hv,
                    checkpoint_sha256=info["checkpoint_sha256"],
                )
            )
            if info["sampler"] == "target_iid":
                fronts[-1].update(reward=info["reward"], sampler=info["sampler"])
            _write(args.recommendations_output / "grid_hv.json", fronts)
        del model
    require(
        len(results) == count == len({row["tag"] for row in results}), "Missing or duplicate test points"
    )
    fixed = [row for row in results if "fixed_omega" in row]
    if fixed:
        # Fixed ω=1 may have no eligible epoch. Never score a partial grid.
        unavailable = set()
        for directory in training:
            cfg = read(base / directory / "config.json")
            if cfg.get("loss") and cfg.get("fixed_omega") == 1:
                for seed in cfg["seeds"]:
                    cell = base / directory / f"seed-{seed}" / f"F1_{cfg['loss']}"
                    if read(cell / "result.json").get("status") == "no_feasible_checkpoint":
                        unavailable.add((seed, cfg["loss"]))
        if unavailable:
            print("No complete Fixed grid for", sorted(unavailable))
        fronts.extend(fixed_fronts([r for r in fixed if (r["seed"], r["method"]) not in unavailable]))
        _write(args.recommendations_output / "grid_hv.json", fronts)
    print("Complete", len(results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--root", type=Path, help="Prepared dataset root. Defaults to BASE/results")
    p.add_argument(
        "--training", action="append", help="Directory under --base. Repeat for all five Fixed weights."
    )
    p.add_argument("--recommendations-output", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=1536)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    with _lock(args.recommendations_output):
        evaluate(args)


if __name__ == "__main__":
    main()
