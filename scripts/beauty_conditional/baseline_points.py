"""Reproducible CPU references for the Beauty dashboard, outside training queues."""
import argparse
from pathlib import Path
import json

import torch
from torch.utils.data import DataLoader

from scripts.beauty_conditional.classic_full import ConditionalTiger
from scripts.beauty_conditional.evaluate import SIDTrie, decode
from scripts.mor_amazon.inputs import load_inputs, sha256_file

@torch.inference_mode()
def main(inputs_root, output):
    torch.set_num_threads(4)
    inputs = load_inputs("beauty", "tiger", inputs_root)
    model = ConditionalTiger(inputs.model, conditional=False).eval()
    teacher = inputs.teacher.eval()
    trie = SIDTrie(inputs.tokens, "cpu")
    root = inputs_root / "inputs/beauty"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, width, loader in [("validation", 10, inputs.dm.val_dataloader()),
                                 ("test", 20, inputs.dm.test_dataloader())]:
        batches = DataLoader(loader.dataset, batch_size=128, shuffle=False,
                             num_workers=0, collate_fn=loader.collate_fn)
        for tag in ("sasrec", "tiger"):
            rankings, targets = [], []
            for batch in batches:
                if tag == "sasrec":
                    top = teacher.generate(batch, num_return_sequences=width, exclude_seen_items=True)
                else:
                    top, _ = decode(model, batch, trie, decoder="beam", num_beams=width,
                                    num_return_sequences=width)
                top = top[:, :10]
                history = batch["history_item_ids"].masked_fill(~batch["history_mask"].bool(), 0)
                assert top.min() >= 1 and top.max() <= len(inputs.tokens)
                assert not (top[:, :, None] == history[:, None, :]).any()
                assert top.sort(1).values.diff().gt(0).all()
                rankings.append(top)
                targets.append(batch["target_item_ids"].reshape(-1))
            top = torch.cat(rankings)
            assert top.shape == (22363, 10)
            hit = top == torch.cat(targets)[:, None]
            point = dict(model=tag, split=split, users=len(top), exclude_seen_items=True,
                         input_manifest_sha256=inputs.manifest_sha256,
                         checkpoint=sha256_file(root / tag / "best.pt"),
                         split_sha256=sha256_file(root / f"{split}.parquet"),
                         protocol="eligible_children" if tag == "tiger" else "full_catalog",
                         beam=width if tag == "tiger" else None,
                         ndcg=(hit / torch.arange(2, 12, dtype=torch.float64).log2()).sum(1).mean().item(),
                         novelty=inputs.novelty[top].double().mean().item(),
                         coverage=top.unique().numel() / len(inputs.tokens))
            print(tag, split, point, flush=True)
            rows.append(point)
            output.with_suffix(".tmp").write_text(json.dumps(rows, indent=2)+"\n")
            output.with_suffix(".tmp").replace(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON file")
    args = parser.parse_args()
    main(args.root, args.output)
