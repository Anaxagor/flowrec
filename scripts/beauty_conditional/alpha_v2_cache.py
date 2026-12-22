"""Beauty LOO exact eligible partitions for B^4 * V^alpha and highest-reward negatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from flowrec.rewards.sasrec import SASRecRewardConfig, transform_sasrec_scores
from scripts.beauty_conditional.alpha_cache import ALPHAS, AlphaCache
from scripts.beauty_conditional.alpha_historical_cache import DEFAULT_BUNDLE, DEFAULT_SOURCE, legacy_module
from scripts.beauty_conditional.inputs import ROOT, load_inputs, read_json, require

OLD = ROOT / "artifacts/beauty_alpha_tb_local"
OUTPUT = ROOT / "artifacts/beauty_alpha_tb_v2"
TOP = 5


def eligible_rewards(base, novelty, history, positives):
    power = base.double().pow(4)
    seen_row, seen_col = torch.where(history > 0)
    power[seen_row, history[seen_row, seen_col] - 1] = 0.0
    z, top = [], []
    for alpha in ALPHAS:
        mass = power * novelty.double().pow(alpha)
        z.append(mass.sum(1).log())
        mass.scatter_(1, positives[:, None] - 1, 0.0)
        best = mass.topk(TOP, dim=1)
        require((best.values[:, -1] > 0).all(), "Too few eligible negatives")
        top.append(best.indices + 1)
    return torch.stack(z, 1), torch.stack(top, 1)


def choose_negative(nominees, excluded):
    allowed = ~(nominees[:, :, None] == excluded[:, None, :]).any(-1)
    require(allowed.any(1).all(), "All cached best negatives are excluded")
    return nominees.gather(1, allowed.long().argmax(1, keepdim=True)).squeeze(1)


class V2AlphaCache(AlphaCache):
    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        require(
            self.manifest.get("schema") == 2 and self.manifest["base_power"] == 4,
            "Expected v2 eligible cache",
        )
        self.top = np.load(Path(path) / "best_negatives.npy", mmap_mode="r")
        self.history = np.load(Path(path) / "history.npy", mmap_mode="r")
        require(
            self.top.shape == (*self.log_z.shape, TOP) and len(self.history) == len(self.base),
            "Invalid v2 shapes",
        )

    def lookup(self, example_indices, candidate_item_ids, alpha):
        log_r, log_z = super().lookup(example_indices, candidate_item_ids, alpha)
        rows = example_indices.detach().cpu().numpy()
        items = candidate_item_ids.detach().cpu().numpy()
        log_base = np.log(self.base[rows[:, None], items - 1].astype(np.float64))
        seen = (items[:, :, None] == self.history[rows, None, :]).any(-1)
        log_r += torch.from_numpy(3 * log_base).to(log_r.device)
        return log_r.masked_fill(torch.from_numpy(seen).to(log_r.device), -torch.inf), log_z

    def best_negative(self, example_indices, alpha, excluded_item_ids):
        rows = example_indices.detach().cpu().numpy()
        alpha = torch.as_tensor(alpha).detach().cpu().numpy()
        alpha = np.broadcast_to(alpha.reshape(-1), rows.shape)
        require(
            np.isin(alpha, ALPHAS).all() and np.all((rows >= 0) & (rows < len(self.base))),
            "Invalid row or alpha",
        )
        ids = self.top[rows, np.searchsorted(ALPHAS, alpha)].astype(np.int64)
        return choose_negative(torch.from_numpy(ids).to(excluded_item_ids.device), excluded_item_ids)


def diagnostics(bases, novelty, history, rows):
    """Same reproducibly sampled real histories for all bases, powers, and alpha."""
    result = []
    for family, base in bases.items():
        sampled = base[rows].astype(np.float64)
        seen = np.zeros_like(sampled, dtype=bool)
        r, col = np.where(history[rows] > 0)
        seen[r, history[rows][r, col] - 1] = True
        for tau in (1, 4):
            for alpha in ALPHAS:
                mass = sampled**tau * novelty.astype(np.float64) ** alpha
                values = {}
                for masked in (False, True):
                    if masked:
                        mass[seen] = 0
                    q = mass / mass.sum(1, keepdims=True)
                    ordered = np.sort(q, axis=1)
                    suffix = "" if masked else "_before_mask"
                    values["top10_mass" + suffix] = ordered[:, -10:].sum(1)
                    values["top100_mass" + suffix] = ordered[:, -100:].sum(1)
                    values["inverse_simpson" + suffix] = 1 / (q * q).sum(1)
                    values["entropy_effective_support" + suffix] = np.exp(
                        -(q * np.log(q.clip(min=np.finfo(float).tiny))).sum(1)
                    )
                    values["seen_mass_after_mask" if masked else "seen_mass_before_mask"] = (q * seen).sum(1)
                result.append(
                    dict(
                        family=family,
                        tau=tau,
                        alpha=alpha,
                        **{
                            k: dict(mean=float(v.mean()), median=float(np.median(v)))
                            for k, v in values.items()
                        },
                    )
                )
    return dict(
        rows=rows.tolist(),
        sample="256 train row indices, uniform without replacement, numpy default_rng(42)",
        interpretation="Mass concentration is measurable; the fraction of noisy items is unidentified without relevance labels.",
        statistics=result,
    )


def verify(folder, batch_size):
    base, novelty, z, history, targets, top = (
        np.load(folder / f"{name}.npy", mmap_mode="r")
        for name in ("base_reward", "novelty", "log_z", "history", "positive_item", "best_negatives")
    )
    weights = novelty.astype(np.float64)[None, :] ** np.array(ALPHAS)[:, None]
    worst = np.zeros(len(ALPHAS))
    for start in range(0, len(base), batch_size):
        end = min(start + batch_size, len(base))
        span = slice(start, end)
        counts = base[span].astype(np.float64) ** 4
        require(np.isfinite(counts).all() and (counts > 0).all(), "Nonfinite or nonpositive base")
        seen_row, seen_col = np.where(history[span] > 0)
        counts[seen_row, history[span][seen_row, seen_col] - 1] = 0
        sums = np.einsum("bi,ki->bk", counts, weights)
        worst = np.maximum(worst, np.abs(np.exp(-z[span]) * sums - 1).max(0))
        nominees = top[span]
        require(
            (nominees >= 1).all()
            and (nominees <= counts.shape[1]).all()
            and np.all(nominees != targets[span, None, None])
            and not np.any(nominees[:, :, :, None] == history[span, None, None, :])
            and (np.diff(np.sort(nominees, axis=2), axis=2) > 0).all(),
            "Invalid cached negatives",
        )
    require((worst < 1e-11).all(), f"Normalization error {worst}")
    return worst.tolist()


@torch.inference_mode()
def prepare(out, batch_size):
    require(
        batch_size > 0 and not any((out / k).exists() for k in ("A", "B", "concentration.json")),
        "Invalid batch size or existing v2 outputs",
    )
    cfg = read_json(DEFAULT_SOURCE)
    inputs = load_inputs(cfg)
    old = {
        k: AlphaCache(OLD / path, input_manifest_sha256=inputs.manifest_sha256, base_family=k)
        for k, path in (("historical", "cache_historical"), ("sasrec", "cache"))
    }
    hist = old["historical"].manifest
    for k, target in (("historical", "cache_historical"), ("sasrec", "cache")):
        for name in ("base_reward.npy", "novelty.npy"):
            require(
                sha256_file(OLD / target / name) == old[k].manifest["output_sha256"][name],
                "Source cache checksum mismatch",
            )
    novelty = inputs.novelty[1:].numpy()
    require(all(np.array_equal(v.novelty, novelty) for v in old.values()), "Train novelty mismatch")
    legacy = legacy_module(
        DEFAULT_BUNDLE.parent / "sasrec_source.py", hist["historical_sasrec_source_sha256"]
    )
    (ckpt,) = (k for k in hist["historical_source_assets_sha256"] if k.endswith("/best.pt"))
    require(
        sha256_file(DEFAULT_BUNDLE / ckpt) == hist["teacher_checkpoint_sha256"], "Historical teacher mismatch"
    )
    payload = torch.load(DEFAULT_BUNDLE / ckpt, map_location="cpu", weights_only=True)
    teacher = legacy.SASRec(legacy.SASRecConfig(**payload["model_config"])).eval()
    teacher.load_state_dict(payload["model_state_dict"], strict=True)
    c_config = SASRecRewardConfig(transform="softplus")
    dataset, collate = create_indexed_parts(inputs.dm, None)
    n, m = len(dataset), len(novelty)
    require(
        old["historical"].base.shape == (n, m)
        and hist["ordered_examples_sha256"] == old["sasrec"].manifest["ordered_examples_sha256"],
        "Example alignment mismatch",
    )
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        for key in ("A", "B"):
            (tmp / key).mkdir()
        a = np.lib.format.open_memmap(tmp / "A/base_reward.npy", mode="w+", dtype="f4", shape=(n, m))
        shutil.copyfile(OLD / "cache_historical/base_reward.npy", tmp / "B/base_reward.npy")
        b = np.load(tmp / "B/base_reward.npy", mmap_mode="c")
        h = np.zeros((n, inputs.dm.cfg.max_history_len), dtype=np.int16)
        target = np.empty(n, dtype=np.int16)
        stats = {
            k: (np.empty((n, len(ALPHAS)), dtype="f8"), np.empty((n, len(ALPHAS), TOP), dtype="i2"))
            for k in ("A", "B")
        }
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sl = slice(start, end)
            batch = collate(range(start, end))
            require(torch.equal(batch["example_indices"], torch.arange(start, end)), "Train rows reordered")
            history = batch["history_item_ids"].masked_fill(~batch["history_mask"].bool(), 0)
            positive = batch["target_item_ids"]
            require((~history.eq(positive[:, None])).all(), "Train positive appears in history")
            h[sl, : history.size(1)] = history.numpy()
            target[sl] = positive.numpy()
            softplus = transform_sasrec_scores(teacher.score_items(batch), c_config)[:, 1:]
            a[sl] = softplus.numpy()
            for key, base in (("A", softplus), ("B", torch.from_numpy(b[sl]))):
                zs, top = eligible_rewards(base, inputs.novelty[1:], history, positive)
                stats[key][0][sl] = zs.numpy()
                stats[key][1][sl] = top.numpy()
        a.flush()
        sample = np.sort(np.random.default_rng(42).choice(n, 256, replace=False))
        diag = diagnostics(
            dict(A_softplus=a, B_product=b, old_A_sigmoid=old["sasrec"].base), novelty, h, sample
        )
        (tmp / "concentration.json").write_text(json.dumps(diag, indent=2, allow_nan=False) + "\n")
        for key, family in (("A", "sasrec"), ("B", "historical")):
            folder = tmp / key
            for name, arr in (
                ("novelty", novelty),
                ("log_z", stats[key][0]),
                ("best_negatives", stats[key][1]),
                ("history", h),
                ("positive_item", target),
            ):
                np.save(folder / f"{name}.npy", arr)
            worst = verify(folder, batch_size)
            meta = {
                field: hist[field]
                for field in (
                    "dataset",
                    "split",
                    "ordered_examples_sha256",
                    "ordered_id2item_sha256",
                    "ordered_id2user_sha256",
                    "teacher_checkpoint_sha256",
                    "item_features_sha256",
                    "historical_sasrec_source_sha256",
                    "novelty",
                )
            }
            meta.update(
                schema=2,
                base_family=family,
                base_power=4,
                alphas=ALPHAS,
                train_examples=n,
                catalog_items=m,
                input_manifest_sha256=inputs.manifest_sha256,
                source_product_manifest_sha256=sha256_file(OLD / "cache_historical/manifest.json"),
                base_reward=hist["C"] if key == "A" else hist["base_reward"],
                reward="base_reward**4 * novelty**alpha; no post-composition floor",
                support="all catalog items except distinct observed history IDs and padding; train target eligible",
                best_negatives="top five by the exact target at each alpha, excluding history and logged target; ties interchangeable",
                indexing="train example row, one-based item IDs, base matrix column = item_id - 1",
                verified_normalization_rows=n,
                max_abs_normalized_mass_error=worst,
                output_sha256={f.name: sha256_file(f) for f in sorted(folder.glob("*.npy"))},
            )
            if key == "B":
                require(
                    meta["output_sha256"]["base_reward.npy"] == hist["output_sha256"]["base_reward.npy"],
                    "Product base changed",
                )
            (folder / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        for name in ("concentration.json", "A", "B"):
            (tmp / name).rename(out / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare(args.output, args.batch_size)
