"""Exact full-catalog SASRec x train-novelty partition functions for Beauty LOO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.inputs import EPS, ROOT, load_inputs, read_json, require
from scripts.beauty_conditional.train import teacher_scores

ALPHAS = (0, 1, 2, 4, 8)
DEFAULT_SOURCE = ROOT / "artifacts/beauty_conditional_20261203/manifest.json"
DEFAULT_CACHE = ROOT / "artifacts/beauty_alpha_tb_local/cache"


def log_normalizers(base, novelty):
    powers = novelty.astype(np.float64)[:, None] ** ALPHAS
    return np.log(base.astype(np.float64) @ powers)


def catalog_batch(logits, novelty):
    base = logits.float().sigmoid().clamp_min(EPS).numpy()
    return base, log_normalizers(base, novelty)


class AlphaCache:
    def __init__(self, path, *, input_manifest_sha256=None, base_family=None):
        path = Path(path)
        self.manifest = read_json(path / "manifest.json")
        if base_family is not None:
            require(base_family == self.manifest["base_family"], "Cache base family mismatch")
        if input_manifest_sha256 is not None:
            require(input_manifest_sha256 == self.manifest["input_manifest_sha256"], "Beauty input manifest mismatch")
        require(tuple(self.manifest["alphas"]) == ALPHAS, "Unexpected alpha grid")
        self.base = np.load(path / "base_reward.npy", mmap_mode="r")
        self.novelty = np.load(path / "novelty.npy", mmap_mode="r")
        self.log_z = np.load(path / "log_z.npy", mmap_mode="r")
        n, m = self.manifest["train_examples"], self.manifest["catalog_items"]
        require(self.base.shape == (n, m) and self.novelty.shape == (m,) and
                self.log_z.shape == (n, len(ALPHAS)), "Cache shapes differ from manifest")

    def lookup(self, example_indices, candidate_item_ids, alpha):
        device = candidate_item_ids.device
        rows = example_indices.detach().cpu().numpy()
        items = candidate_item_ids.detach().cpu().numpy()
        require(rows.ndim == 1 and items.ndim == 2 and len(rows) == len(items), "Expected rows [B], items [B,K]")
        require(np.all((rows >= 0) & (rows < self.base.shape[0])) and
                np.all((items >= 1) & (items <= self.base.shape[1])), "Cache index out of bounds")
        alpha = torch.as_tensor(alpha).detach().cpu().numpy().reshape(-1)
        alpha = np.broadcast_to(alpha, rows.shape)
        columns = np.searchsorted(ALPHAS, alpha)
        grid = np.asarray(ALPHAS)
        require(np.all(grid[columns.clip(max=len(grid)-1)] == alpha), "Alpha is outside cached grid")
        indices = items - 1
        log_r = np.log(self.base[rows[:, None], indices].astype(np.float64))
        log_r += alpha[:, None] * np.log(self.novelty[indices].astype(np.float64))
        return torch.from_numpy(log_r).to(device), torch.from_numpy(self.log_z[rows, columns]).to(device)


def verify_normalization(folder, batch_size):
    # Re-read all persisted rewards. Independently sum every normalized row in float64.
    check_base = np.load(folder / "base_reward.npy", mmap_mode="r")
    check_z = np.load(folder / "log_z.npy", mmap_mode="r")
    powers = np.load(folder / "novelty.npy").astype(np.float64)[None, :] ** np.array(ALPHAS)[:, None]
    worst = np.zeros(len(ALPHAS))
    for start in range(0, len(check_base), batch_size):
        chunk = check_base[start:start + batch_size]
        require(np.all(np.isfinite(chunk) & (chunk > 0)), "Invalid base rewards")
        sums = np.einsum("bi,ki->bk", chunk, powers, dtype=np.float64)
        error = np.abs(sums * np.exp(-check_z[start:start + len(chunk)]) - 1)
        worst = np.maximum(worst, error.max(axis=0))
    require(np.all(worst < 1e-11), f"Normalization error {worst}")
    return worst


@torch.inference_mode()
def prepare(source, destination, batch_size):
    require(not destination.exists(), f"Cache destination already exists: {destination}")
    config = read_json(source)
    inputs = load_inputs(config)
    require(inputs.manifest_sha256 == sha256_file(source), "Supplied manifest differs from verified input manifest")
    dataset, collate = create_indexed_parts(inputs.dm, None)
    novelty = inputs.novelty[1:].numpy()
    n, m = len(dataset), len(novelty)
    require(np.all((novelty > 0) & (novelty <= 1)), "Invalid novelty values")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "cache"
        folder.mkdir()
        base = np.lib.format.open_memmap(folder / "base_reward.npy", mode="w+", dtype="f4", shape=(n, m))
        z = np.empty((n, len(ALPHAS)), dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = collate(range(start, end))
            require(torch.equal(batch["example_indices"], torch.arange(start, end)), "Unexpected train row order")
            base[start:end], z[start:end] = catalog_batch(teacher_scores(inputs.teacher, batch), novelty)
        base.flush()
        np.save(folder / "novelty.npy", novelty)
        np.save(folder / "log_z.npy", z)
        worst = verify_normalization(folder, batch_size)
        manifest = dict(schema=1, base_family="sasrec", dataset=config["dataset"], split=config["split"], alphas=ALPHAS,
            train_examples=n, catalog_items=m, input_manifest_sha256=inputs.manifest_sha256,
            ordered_examples_sha256=config["splits"]["train"]["ordered_examples_sha256"],
            ordered_id2item_sha256=config["ordered_id2item_sha256"], ordered_id2user_sha256=config["ordered_id2user_sha256"],
            input_manifest=str(source.resolve().relative_to(ROOT)), teacher_checkpoint_sha256=config["input_sha256"]["sasrec_checkpoint"],
            item_features_sha256=config["output_sha256"]["item_features.parquet"],
            base_reward="C = sigmoid(frozen SASRec final-history logit, temperature 1).clamp_min(1e-6); float32",
            novelty=config["novelty"], reward="R_alpha = C * novelty**alpha; no post-composition floor",
            support="all one-based catalog items including history; padding excluded",
            indexing="row = ordered training example index; column = item_id - 1",
            normalization="log_z[row,alpha_index] = log(sum of R_alpha over all catalog items), float64",
            verified_normalization_rows=n, max_abs_normalized_mass_error=worst.tolist(),
            output_sha256={f.name: sha256_file(f) for f in sorted(folder.glob("*.npy"))})
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        folder.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    require(args.batch_size > 0, "Batch size must be positive")
    print(json.dumps(prepare(args.source, args.output, args.batch_size), indent=2))
