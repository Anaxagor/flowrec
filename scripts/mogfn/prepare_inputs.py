"""Audit the verified Beauty bundle. Compute degeneracy only on eligible items."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from scripts.beauty_conditional.reward_pairs import BeautyRewards, PAIRS
from scripts.beauty_conditional.train import teacher_scores, eligible_mask, unique_history, _move, _write
from scripts.mor_amazon.inputs import load_inputs


@torch.inference_mode()
def audit(root, device, batch_size):
    inputs = load_inputs("beauty", "tiger", root)
    data, collate = create_indexed_parts(inputs.dm, None)
    model = BeautyRewards(inputs, root, device)
    teacher = inputs.teacher.eval().to(device)
    counts = Counter()
    for start in range(0, len(data), batch_size):
        idx = list(range(start, min(start + batch_size, len(data))))
        raw = collate(idx)
        if raw["example_indices"].tolist() != idx:
            raise ValueError("Unexpected row order")
        batch = _move(raw, device)
        scores = teacher_scores(teacher, batch)
        allowed = eligible_mask(unique_history(batch), scores.size(1))
        if not allowed.any(1).all():
            raise ValueError("No eligible items")
        values = model.components(batch, scores, ("sasrec", "similarity", "interaction"))
        def record(key, value):
            high = value.masked_fill(~allowed, -torch.inf).amax(1)
            low = value.masked_fill(~allowed, torch.inf).amin(1)
            if not torch.isfinite(high + low).all() or not (low > 0).all():
                raise ValueError("Invalid reward")
            counts[key] += (high == low).sum().item()
        for key, x in values.items():
            record(key, x)
        # At w=1/2 the geometric mean to power 8 is strictly monotone in this product.
        for pair in PAIRS:
            left, right = pair.split("_")
            record(pair, values[left].double() * values[right].double())
        if start % (100 * batch_size) == 0:
            print(start, len(data), dict(counts), flush=True)
    return dict(bundle=inputs.manifest_sha256, split="train", rows=len(data),
                mask="exclude_observed_history", pair_omega=0.5,
                constants={k:dict(rows=v, share=v/len(data)) for k,v in counts.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args()
    if args.batch_size <= 0 or args.output.exists():
        p.error("Use a positive batch size and a fresh output file")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    _write(args.output, audit(args.root, args.device, args.batch_size))
