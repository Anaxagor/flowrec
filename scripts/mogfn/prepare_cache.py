"""Prepare immutable geometric reward components, optionally preserving curriculum logits."""
import argparse
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.ft_methods.mogfn.cache import build, identity
from scripts.beauty_conditional.train import teacher_scores, _move
from scripts.mor_amazon.inputs import load_inputs


def prepare(root, folder, device, smoke, logits):
    inputs = load_inputs("beauty", "tiger", root)
    data, collate = create_indexed_parts(inputs.dm, None)
    n = 64 if smoke else len(data)
    teacher = inputs.teacher.eval().requires_grad_(False).to(device)
    def batches():
        for i in range(0,n,512):
            batch = _move(collate(list(range(i,min(i+512,n)))), device)
            yield batch["example_indices"], teacher_scores(teacher,batch)
    build(folder, identity(inputs.manifest_sha256, root, n, inputs.tokens),
          inputs.novelty[1:].to(device), batches(), logits=logits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--store-logits", action="store_true")
    args = p.parse_args()
    prepare(args.root,args.cache,args.device,args.smoke,args.store_logits)
