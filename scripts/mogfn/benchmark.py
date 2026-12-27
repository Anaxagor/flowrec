"""Compare native TIGER generation and the packed decoder on identical validation histories."""
import argparse
import json
from pathlib import Path
import resource
import statistics
import sys
import time

import torch

from flowrec.evaluation.sid_decoding import decode, unique_history
from flowrec.ft_methods.mogfn.flows import EligibleTrie
from scripts.beauty_conditional.pareto_test import sha256_file, require
from scripts.mor_amazon.inputs import load_inputs
from scripts.beauty_conditional.train import _move


@torch.inference_mode()
def run(args):
    inp = load_inputs("beauty", "tiger", args.root)
    loader = inp.dm.val_dataloader()
    dev = torch.device(args.device)
    batch = _move(loader.collate_fn([loader.dataset[i] for i in range(args.users)]),dev)
    base = inp.model.eval().to(dev)
    trie = EligibleTrie(inp.tokens,dev)
    config = dict(num_beams=args.beam,num_return_sequences=args.k)
    stats = dict(users=args.users, split="validation", bundle=inp.manifest_sha256, device=str(dev), **config,
                 normalization="eligible_children", exclude_seen=True, threads=torch.get_num_threads(),
                 source=sha256_file(__file__), weights=sha256_file(args.root/"inputs/beauty/tiger/best.pt"))

    def measure(name, fn):
        fn()
        times = []
        for _ in range(args.repeats):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            start = time.perf_counter()
            value = fn()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            times.append(time.perf_counter()-start)
        stats[name+"_median_seconds"] = statistics.median(times)
        stats[name+"_peak_device_bytes"] = (torch.cuda.max_memory_allocated(dev) if dev.type=="cuda" else None)
        return value

    native = measure("native", lambda: base.generate(batch,exclude_seen_items=True,**config))
    ids, lp = measure("packed", lambda: decode(base,batch,trie,decoder="beam",**config))
    paths = trie.tokens[ids]
    stats["matching_positions"] = int(native.eq(paths).all(-1).sum())
    logits = base.candidate_token_logits(batch,candidate_token_ids=paths)
    trained = trie.transitions(logits,ids,unique_history(batch))[0].sum(-1)
    stats["max_abs_logp_diff"] = (trained-lp).abs().max().item()
    torch.testing.assert_close(trained,lp,rtol=1e-5,atol=2e-5)
    stats["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=="darwin" else 1024)
    stats["repeats"] = args.repeats
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x") as f:
        json.dump(stats,f,indent=2)
    print(stats)
    require(torch.equal(native,paths), "Native and packed rankings differ. Inspect ties and score precision.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--beam",type=int,default=10)
    p.add_argument("--k",type=int,default=10)
    p.add_argument("--users",type=int,default=64)
    p.add_argument("--repeats",type=int,default=3)
    args=p.parse_args()
    if args.beam<args.k or min(args.users,args.repeats,args.k)<1:
        p.error("Invalid beam, k, users or repeats")
    torch.set_num_threads(1)
    run(args)
