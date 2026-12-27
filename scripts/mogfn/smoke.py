"""Exercise training, checkpoint loading and validation-only generation on the verified Beauty bundle."""
import argparse
import copy
import json
from pathlib import Path
import time

import torch

from flowrec.evaluation.sid_decoding import SIDTrie, decode
from flowrec.ft_methods.mogfn.conditioning import RTConditionalTiger
from scripts.beauty_conditional import classic_full as fit, pareto_cache
from scripts.beauty_conditional.train import ConditionalTiger, _move
from scripts.mor_amazon.inputs import load_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(),4))
    stem=args.output
    stem.mkdir(exist_ok=False,parents=True)
    data = load_inputs("beauty","tiger",args.root)
    loader=data.dm.val_dataloader()
    batch = _move(loader.collate_fn([loader.dataset[i] for i in range(8)]),args.device)
    trie=SIDTrie(data.tokens,args.device)
    flags=["--root",str(args.root),"--device",args.device,"--smoke"]
    trial=["--section5","--accuracy-floor=.95","--snapshot-every=1","--metrics-only-validation"]
    if args.cache:
        trial += ["--reward-cache",str(args.cache)]
    ranks=stem/"ranks"
    groups={
        "geometric":["--tau=8", "--injection=decoder_additive", "--encoding=raw"],
        "fixed":["--tau=8", "--fixed-omega=0.5", "--historical-beam"],
        "historical_film":["--tau=8", "--injection=decoder_film", "--encoding=raw", "--historical-beam"],
        "ranks":["--pareto-cache",str(ranks)],
        "policy_tb":trial+["--loss=tb","--injection=decoder_film","--path-sampler=policy","--auxiliary-draws=4"],
        "target_subtb":trial+["--loss=subtb","--injection=decoder_token","--path-sampler=target","--detach-conditioner"],
    }
    fit._write(stem/"plan.json",dict(bundle=data.manifest_sha256,flags=flags,groups=groups))
    pareto_cache.build(data,ranks,args.device,smoke=True)
    report=[]
    for group,options in groups.items():
        dest=stem/group
        arguments=fit.parse_args(flags+options+["--output",str(dest)])
        start=time.monotonic()
        with fit._lock(dest):
            fit.run(arguments)
        config=json.loads((dest/"config.json").read_bytes())
        for f in dest.glob("seed-*/*/result.json"):
            result=json.loads(f.read_bytes())
            key="best.pt" if result["best"] is not None else "last.pt"
            state=torch.load(f.parent/key,map_location="cpu",weights_only=True)
            if state["meta"]!=result["meta"] or state["meta"]["config"]!=fit.sha256_file(dest/"config.json"):
                raise RuntimeError("Checkpoint does not belong to smoke config")
            if config["conditional"]:
                m=RTConditionalTiger(data.model,**config["architecture"])
            else:
                m=ConditionalTiger(copy.deepcopy(data.model),conditional=False)
            m.load_state_dict(state["model"],strict=True)
            m.to(args.device).eval()
            opts=dict(decoder="beam",num_beams=20,num_return_sequences=10)
            if config["conditional"]:
                ids,logp=m.decode(dict(batch,omega=.5),trie,**opts)
            else:
                ids,logp=decode(m,batch,trie,**opts)
            if (not logp.isfinite().all() or ids.shape!=(8,10) or (ids.sort(1).values.diff(dim=1)==0).any()):
                raise RuntimeError("Invalid generated list")
            report.append(dict(group=group,cell=f.parent.name,weights=key,
                               config=state["meta"]["config"],loaded=True,users=len(ids),
                               status=result.get("status","selected"),seconds=time.monotonic()-start))
            fit._write(stem/"checks.json",report)
    if len(report)!=sum(len(json.loads((stem/g/"config.json").read_bytes())["cells"]) for g in groups):
        raise RuntimeError("Missing validation results")
    print("Validated checkpoint round trips",len(report))


if __name__=="__main__":
    main()
