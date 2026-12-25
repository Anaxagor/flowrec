"""Reproduce the selected validation points only. Keep the original runs immutable."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.beauty_conditional.pareto_test import (
    SIDTrie, decode, planned_runs, restore, require, sha256_file, _lock, _write,
)
from scripts.mor_amazon.inputs import load_inputs


@torch.inference_mode()
def measure(model, batches, trie, novelty, point):
    omega = point["omega"]
    tops = []
    with (nullcontext() if omega is None else model.decoder_condition(float(omega))):
        for batch in batches:
            if omega is not None:
                batch = dict(batch, omega=torch.full((len(batch["user_ids"]),), float(omega), device="cuda"))
            items, _ = decode(model, batch, trie, decoder="beam", num_beams=10, num_return_sequences=10)
            tops.append(items.cpu())
    top = torch.cat(tops)
    gold = torch.cat([b["target_item_ids"].reshape(-1).cpu() for b in batches])
    require(top.shape == (22363, 10) and top.min() >= 1 and top.max() <= 12101, "Invalid ranking")
    require(top.sort(1).values.diff().gt(0).all(), "Duplicate recommendation")
    ndcg = ((top == gold[:, None]) / torch.arange(2, 12, dtype=torch.float64).log2()).sum(1).mean().item()
    nov = novelty[top].mean().item()
    require(abs(ndcg - point["ndcg"]) < 1e-10 and abs(nov - point["novelty"]) < 1e-10,
            f"Replay mismatch: {ndcg, nov} vs {point['ndcg'], point['novelty']}")
    return dict(ndcg=ndcg, novelty=nov, distinct=top.unique().numel())


def main(loss, base, out, root):
    inputs = load_inputs("beauty", "tiger", root)
    dataset = inputs.dm.val_dataloader()
    require(len(dataset.dataset) == 22363 and len(inputs.tokens) == 12101, "Unexpected Beauty data")
    batches = [{k: v.cuda() if torch.is_tensor(v) else v for k, v in b.items()}
               for b in DataLoader(dataset.dataset, batch_size=512, shuffle=False,
                                   collate_fn=dataset.collate_fn, num_workers=0)]
    trie = SIDTrie(inputs.tokens, "cuda")
    receipt = out / "points.json"
    records = json.loads(receipt.read_text()) if receipt.exists() else {}
    studies = sorted(p.parent.name for p in base.glob("*/config.json"))
    require(len(studies) == 10, "Incomplete queue")
    for group in studies:
        for path, meta, info, rows in planned_runs(base, inputs.manifest_sha256, group):
            require(info["method"] == loss, "Wrong loss")
            key = info["run"]
            source = dict(run=key, checkpoint=info["checkpoint_sha256"], config=info["config_sha256"],
                          split="validation", beam=10, eligible_children=True, exclude_seen=True,
                          bundle=inputs.manifest_sha256, users=22363, catalog=12101,
                          epoch=info["best_epoch"], script=sha256_file(__file__))
            if key in records:
                require(records[key]["source"] == source, "Existing coverage has different provenance")
                continue
            model = restore(inputs, path, meta, info, "cuda")
            points = []
            for row in rows:
                require(row["batch_size"] == 512 and row["users"] == 22363 and
                        row["num_beams"] == row["num_return_sequences"] == 10, "Wrong protocol")
                metrics = measure(model, batches, trie, inputs.novelty.double(), row)
                points.append(dict(omega=row["omega"], **metrics))
            del model
            records[key] = dict(source=source, points=points)
            _write(receipt, records)
            print(key, len(records), "checkpoints", sum(len(r["points"]) for r in records.values()), "points", flush=True)
    print("Complete", loss, len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loss", choices=["db", "prefix_ce", "tb"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Same parent as queue_args --output")
    args = parser.parse_args()
    base = args.output.resolve() / args.loss
    dest = base / "validation_coverage"
    with _lock(dest):
        main(args.loss, base, dest, args.root)
