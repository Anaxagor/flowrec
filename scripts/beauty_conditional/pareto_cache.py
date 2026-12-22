"""Dense exact Pareto labels on eligible Beauty training histories, in dataset order."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.train import (
    _move, _write, eligible_mask, log_components, teacher_scores, unique_history,
)
from scripts.mor_amazon.inputs import load_inputs

LABELS = ["survival", "depth"]


def ranker(directory, novelty):
    """Compile the two-coordinate sweep. Lower novelty index means higher novelty."""
    source = Path(__file__).with_name("pareto_ranks.cpp")
    lib = directory.resolve() / "pareto_ranks.so"
    subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", str(source), "-o", str(lib)],
                   check=True)
    fn = ctypes.CDLL(str(lib)).pareto_ranks
    ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, ndim=1, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ptr(np.float64), ptr(np.int32),
                   ptr(np.uint8), ptr(np.uint16), ptr(np.uint16)]
    fn.restype = None
    novelty = np.asarray(novelty, dtype=np.float64)
    if novelty.ndim != 1 or not 0 < novelty.size <= 65535 or not np.isfinite(novelty).all():
        raise ValueError("Expected 1..65535 finite novelty values")
    levels, inverse = np.unique(-novelty, return_inverse=True)
    codes = np.ascontiguousarray(inverse + 1, dtype=np.int32)

    def ranks(scores, allowed):
        scores = np.ascontiguousarray(scores, dtype=np.float64)
        allowed = np.ascontiguousarray(allowed, dtype=np.uint8)
        if scores.shape != codes.shape or allowed.shape != codes.shape or not np.isfinite(scores).all():
            raise ValueError("Invalid catalogue row")
        result = np.zeros((2, codes.size), dtype=np.uint16)
        fn(codes.size, levels.size, scores, codes, allowed, result[0], result[1])
        return result

    return ranks


def identity(inputs, n):
    return dict(bundle=inputs.manifest_sha256, dataset="beauty", split="train",
                rows=n, items=len(inputs.tokens), labels=LABELS, masking="unique_history",
                source={file.name: sha256_file(file) for file in (
                    Path(__file__), Path(__file__).with_name("pareto_ranks.cpp"),
                    Path(__file__).with_name("train.py"), Path("flowrec/data/indexed_batches.py"))})


def targets(rows, device):
    ranks = torch.from_numpy(rows.astype(np.int32, copy=False)).to(device, dtype=torch.float64)
    weights = ranks.clamp_min(1).reciprocal().masked_fill_(ranks == 0, 0)
    return weights / weights.sum(1, keepdim=True)


def load_ranks(inputs, directory, n):
    path = directory / "ranks.npy"
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["identity"] != identity(inputs, n) or manifest["file_sha256"] != sha256_file(path):
        raise ValueError("Pareto rank cache provenance mismatch")
    cache = np.load(path, mmap_mode="r")
    if cache.shape != (n, len(LABELS), len(inputs.tokens)) or cache.dtype != np.uint16:
        raise ValueError("Invalid rank cache")
    return cache, manifest


@torch.no_grad()
def build(inputs, directory, device, smoke=False):
    directory.mkdir(parents=True, exist_ok=False)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    n = 64 if smoke else len(dataset)
    m = len(inputs.tokens)
    teacher = inputs.teacher.to(device).eval().requires_grad_(False)
    novelty = inputs.novelty[1:].to(device)
    _, nov = log_components(torch.zeros_like(novelty), novelty)
    rank = ranker(directory, nov.cpu().numpy())
    path = directory / "ranks.npy"
    cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16, shape=(n, 2, m))
    start = time.monotonic()
    history_hash = hashlib.sha256()
    fronts = []
    print("Ranking", n, "train histories over", m, "items", flush=True)
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, n, 256):
            idx = list(range(i, min(i + 256, n)))
            data = collate(idx)
            if data["example_indices"].tolist() != idx:
                raise RuntimeError("Collation changed row order")
            for key in ("history_item_ids", "history_mask", "target_item_ids"):
                history_hash.update(data[key].numpy().tobytes())
            batch = _move(data, device)
            score, _ = log_components(teacher_scores(teacher, batch), novelty)
            ok = eligible_mask(unique_history(batch), m).cpu().numpy()
            rows = np.stack(list(pool.map(rank, score.cpu().numpy(), ok)))
            if (not np.array_equal(rows[:, 0] > 0, ok) or not np.array_equal(rows[:, 1] > 0, ok)
                    or not np.array_equal(rows[:, 0] == 1, rows[:, 1] == 1)
                    or np.any(rows[:, 0] < rows[:, 1])):
                raise RuntimeError("Rank or support inconsistency")
            cache[i:i + len(idx)] = rows
            fronts.extend((rows[:, 0] == 1).sum(1).tolist())
            if i % 16384 == 0 or i + len(idx) == n:
                print("ranked", i + len(idx), "seconds", round(time.monotonic() - start, 2), flush=True)
    cache.flush()
    info = dict(identity=identity(inputs, n), history_sha256=history_hash.hexdigest(),
                rank_seconds=time.monotonic() - start, file_sha256=sha256_file(path),
                first_front_mean=float(np.mean(fronts)), first_front_min=min(fronts), bytes=path.stat().st_size)
    _write(directory / "manifest.json", info)
    print("Cache complete", info["first_front_mean"], info["file_sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.manual_seed(42)
    build(load_inputs("beauty", "tiger", args.root), args.cache, args.device, args.smoke)
