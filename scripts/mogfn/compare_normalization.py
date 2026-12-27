"""Paired validation ablation. Never export test receipts or select checkpoints here."""
import argparse
from contextlib import nullcontext
import math
from pathlib import Path

import pandas as pd
import torch

from flowrec.evaluation.mogfn_metrics import avg, evaluate_ranking
from flowrec.evaluation.sid_decoding import SIDTrie, paired_beam
from scripts.beauty_conditional.pareto_test import _write, require, restore, sha256_file
from scripts.mogfn.diagnose import candidates, validation_data


@torch.inference_mode()
def run(args):
    inputs, batches, features, *_ = validation_data(args)
    trie = SIDTrie(inputs.tokens, args.device)
    models = list(candidates(args.points, inputs))
    if args.only:
        models = [m for m in models if m[0] in args.only]
        require({m[0] for m in models} == set(args.only), "Requested checkpoint is missing")
    for name, path, _, info in models:
        require(path.is_file() and sha256_file(path) == info["checkpoint_sha256"], f"Wrong weights for {name}")
    initial = sha256_file(args.root/"inputs/beauty/tiger/best.pt")
    sources = [Path(__file__), Path("scripts/mogfn/diagnose.py"), Path("flowrec/evaluation/sid_decoding.py"),
               Path("flowrec/evaluation/mogfn_metrics.py"), Path("flowrec/models/tiger.py"),
               Path("flowrec/ft_methods/mogfn/conditioning.py"), Path("flowrec/models/sid_beam.py"),
               Path("scripts/beauty_conditional/pareto_test.py"), *args.points]
    manifest = dict(scope="normalization_ablation_only", split="validation", primary="eligible_children",
                    comparison="full_vocabulary", exclude_seen_items=True, constrain_valid_sequences=True,
                    bundle=inputs.manifest_sha256, cohort=sha256_file(args.cohort), histories=args.histories,
                    num_beams=args.beam, num_return_sequences=args.k, temperature=1., batch=args.batch,
                    device=args.device, torch=str(torch.__version__), initial=initial,
                    checksums={str(f):sha256_file(f) for f in sources},
                    checkpoints={k:r["checkpoint_sha256"] for k,_,_,r in models})
    args.output.mkdir(parents=True, exist_ok=False)
    _write(args.output/"manifest.json", manifest)
    rows = []

    def compare(model, name, omega, digest, seed, conditional):
        output = {"eligible_children": [], "full_vocabulary": []}
        with model.decoder_condition(omega) if conditional else nullcontext():
            for batch in batches:
                pair = paired_beam(model, batch, trie, num_beams=args.beam, num_return_sequences=args.k)
                for mode, (ids, _) in pair.items():
                    output[mode].append(ids-1)
        primary, alternate = (torch.cat(parts) for parts in output.values())
        row = dict(model=name, omega=omega, checkpoint=digest, seed=seed, split="validation",
                   scope=manifest["scope"], num_beams=args.beam, k=args.k, histories=args.histories)
        values = [avg(evaluate_ranking(top, features)) for top in (primary, alternate)]
        for metric, x in values[0].items():
            y = values[1][metric]
            row["eligible_children_"+metric] = x
            row["full_vocabulary_"+metric] = y
            row["delta_"+metric] = x-y
        for k in (5,10,20):
            if k <= args.k:
                row[f"overlap{k}"] = (primary[:,:k,None]==alternate[:,None,:k]).any(2).double().mean().item()
        row["top1_change"] = (primary[:,0]!=alternate[:,0]).double().mean().item()
        rows.append({k:None if isinstance(v,float) and not math.isfinite(v) else v for k,v in row.items()})
        print(name, omega, len(rows), flush=True)

    compare(inputs.model.eval().to(args.device), "initial_sft", None, initial, None, False)
    inputs.model.cpu()
    for name, path, meta, info in models:
        model = restore(inputs, path, meta, info, args.device)
        conditional = info["selection_grid"] != [None]
        grid = info["selection_grid"] if conditional else [info.get("fixed_omega")]
        for w in grid:
            compare(model, name, w, info["checkpoint_sha256"], info["seed"], conditional)
        del model
    pd.DataFrame(rows).to_csv(args.output/"paired_validation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cohort", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--points", nargs="+", type=Path, default=[], help="Checkpoint receipts only")
    parser.add_argument("--only", action="append", help="Repeat to select specific model names")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--histories", type=int, default=512)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--beam", type=int, default=20)
    parser.add_argument("--k", type=int, choices=(5,10,20), default=20)
    args = parser.parse_args()
    if args.batch < 1 or args.beam < args.k:
        parser.error("Use a positive batch size and beam width >= k")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    run(args)
