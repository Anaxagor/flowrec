"""Validation only. Compare exact policy, ancestral sampling and ranking on the same histories."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import pandas as pd
import torch

from flowrec.evaluation import mogfn_metrics as metrics
from flowrec.evaluation.sid_decoding import decode, unique_history
from flowrec.ft_methods.mogfn.flows import EligibleTrie
from flowrec.ft_methods.mogfn.sampling import policy_paths
from flowrec.ft_methods.mogfn.scalarization import dense_target, eligible_mask
from flowrec.evaluation.sid_exact import Exhaustive, batches
from scripts.beauty_conditional.pareto_test import restore, _write, _lock, sha256_file, require
from scripts.beauty_conditional.train import teacher_scores
from scripts.beauty_conditional.sequential_front import build_band
from scripts.mor_amazon.inputs import load_inputs

GRID = [i/20 for i in range(21)]


def candidates(files, inputs):
    """Use only the identity and checkpoint receipt. No test metrics enter this audit."""
    unique = set()
    for path in files:
        for row in json.loads(path.read_bytes()):
            if row["omega"] not in (0, None):
                continue
            require(row["beam_normalization"] == "eligible_children" and
                    row["input_manifest_sha256"] == inputs.manifest_sha256, str(path))
            name = row["method"] + "-" + row["run"].split("/")[0] + "-" + str(row["seed"])
            if row["sampler"] == "target_iid":
                name += "-" + row["reward"]
            require(name not in unique and Path(name).name == name, f"Duplicate or invalid name {name}")
            unique.add(name)
            folder = next((p/row["run"] for p in path.parents[:4] if (p/row["run"]/"result.json").is_file()), None)
            require(folder is not None, f"Missing metadata for {name}")
            result = json.loads((folder/"result.json").read_bytes())
            config = folder.parents[1]/"config.json"
            cfg = json.loads(config.read_bytes())
            require(sha256_file(config) == row["config_sha256"] == result["meta"]["config"] and
                    result["best"]["validation"]["checkpoint"] == row["checkpoint_sha256"] and
                    result["best"]["epoch"] == row["best_epoch"] and cfg["input_manifest"] == inputs.manifest_sha256
                    and cfg["normalization"] == "eligible_children", f"Unverified checkpoint receipt for {name}")
            if row["reward"] in ("ray","integrated"):
                require(cfg["sampler"] == "target_iid" and cfg["k"] == 10 and
                        row["reward"] in cfg["reward"], f"Wrong sequential teacher for {name}")
            elif row["method"] != "sft":
                reward = cfg["reward"]
                require(row["reward"] == "F1" and row["tau"] == 8 and
                        (reward["F1"] if isinstance(reward,dict) else reward) == "(S^w V^(1-w))^8",
                        f"Expected a geometric teacher for {name}")
            yield name, folder/"best.pt", result["meta"], row


def sample(model, parts, trie, generator, draws, w):
    # Draw independently with replacement. Each SID is actually generated token by token.
    items = []
    for part in parts:
        batch = dict(part, omega=w)
        items.append(policy_paths(model, trie, batch, unique_history(batch), generator, draws, epsilon=0))
    return torch.cat(items)-1


def sampling_stats(draws, p, q):
    freq = torch.zeros_like(p).scatter_add_(1, draws, torch.ones_like(draws, dtype=p.dtype)) / draws.size(1)
    require((p.gather(1, draws) > 0).all(), "Sampler produced an inaccessible leaf")
    return dict(sample_distinct=(freq > 0).sum(1), sample_target_mass=(freq*q).sum(1),
                expected_target_mass=(p*q).sum(1), sample_mode_freq=freq.gather(1, p.argmax(1, keepdim=True)),
                policy_mode_prob=p.max(1).values, sample_tv_pi=metrics.tv(freq, p), sample_tv_q=metrics.tv(freq, q))


def timed(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    x = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return x, time.perf_counter()-start, torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None


@torch.inference_mode()
def validation_data(args):
    inputs = load_inputs("beauty", "tiger", args.root)
    cohort = json.loads(args.cohort.read_bytes())
    device, n = torch.device(args.device), args.histories
    require(cohort["split"] == "validation" and cohort["bundle"] == inputs.manifest_sha256 and
            0 < n <= len(cohort["users"]) and len(set(cohort["indices"][:n])) == n, "Invalid cohort")
    parts = list(batches(inputs.dm.val_dataloader(), cohort["indices"][:n], args.batch, device))
    cat = lambda key: torch.cat([b[key].flatten() for b in parts])
    require(cat("user_ids").tolist() == cohort["users"][:n], "Validation histories differ")
    teacher = inputs.teacher.eval().to(device)
    logits = torch.cat([teacher_scores(teacher, b) for b in parts])
    hist = torch.cat([unique_history(b) for b in parts])
    rel, nov = logits.double().sigmoid(), inputs.novelty[1:].to(device).double()
    pop = pd.read_parquet(args.root/"inputs/beauty/item_features.parquet").sort_values("item_id").pop_train
    features = (cat("target_item_ids")-1, rel, nov, torch.tensor(pop.to_numpy(), device=device).double(),
                inputs.tail[1:].bool().to(device), torch.nn.functional.normalize(inputs.vectors[1:].float(), dim=1).to(device))
    eligible = eligible_mask(hist, len(nov))
    require(eligible.gather(1, features[0][:,None]).all(), "Validation target outside eligible catalog")
    return inputs, parts, features, logits, hist, eligible


@torch.inference_mode()
def run(args):
    inputs, parts, features, logits, hist, eligible = validation_data(args)
    device, n = torch.device(args.device), args.histories
    rel, nov = features[1:3]
    models = list(candidates(args.points, inputs))
    if args.only:
        models = [spec for spec in models if spec[0] in args.only]
        require({spec[0] for spec in models} == set(args.only), "Unknown requested model")
    missing = [key for key, path, _, _ in models if not path.is_file()]
    available = [spec for spec in models if spec[0] not in missing][:args.limit]
    require(available, "No verified checkpoint available")
    files = [Path(__file__), Path("flowrec/evaluation/sid_exact.py"),
             Path("scripts/beauty_conditional/pareto_test.py"), Path("scripts/beauty_conditional/train.py"),
             Path("scripts/beauty_conditional/sequential_front.py"), Path("scripts/beauty_conditional/pareto_cache.py"),
             Path("scripts/beauty_conditional/pareto_ranks.cpp"), Path("flowrec/models/tiger.py"), Path("flowrec/models/sid_beam.py"),
             Path("flowrec/evaluation/mogfn_metrics.py"), Path("flowrec/evaluation/sid_decoding.py"),
             *sorted(Path("flowrec/ft_methods/mogfn").glob("*.py"))]
    spec = dict(split="validation", cohort=sha256_file(args.cohort), histories=n, batch=args.batch,
                grid=GRID, bundle=inputs.manifest_sha256, draws=args.draws, seed=args.seed, beam=args.beam,
                device=str(device), torch=str(torch.__version__), missing=missing, normalization="eligible_children",
                checksums={str(f):sha256_file(f) for f in files+args.points},
                models={k:r["checkpoint_sha256"] for k,_,_,r in available})
    receipt = args.output/"manifest.json"
    if receipt.exists():
        require(json.loads(receipt.read_bytes()) == spec, "Diagnostic version changed. Use a new directory.")
    else:
        _write(receipt, spec)
    trie = EligibleTrie(inputs.tokens, device)
    exact = Exhaustive(trie, inputs.tokens.to(device), inputs.model.decoder_start_token_id)
    band = None
    if any(row["reward"] in ("ray","integrated") for _,_,_,row in available):
        band = build_band(inputs, parts, n, device)
    all_rows = []
    for name, path, meta, info in available:
        digest = sha256_file(path)
        require(digest == info["checkpoint_sha256"], f"Wrong checkpoint for {name}")
        dest = args.output / (name+".json")
        grid = [info["fixed_omega"]] if info.get("fixed_omega") is not None else GRID
        if dest.exists():
            rows = json.loads(dest.read_bytes())
            require([r["omega"] for r in rows] == grid and all(r["checkpoint"] == digest for r in rows),
                    f"Wrong resumed results for {name}")
            all_rows.extend(rows)
            continue
        model = restore(inputs, path, meta, info, str(device))
        conditional = info["selection_grid"] != [None]
        gen = torch.Generator(device=device).manual_seed(args.seed)
        rows = []
        for i, w in enumerate(grid):
            omega = nov.new_full((n,), w)
            if info["reward"] in ("ray", "integrated"):
                q = band.target(info["reward"], torch.arange(n,device=device), omega, len(nov))
            else:
                q = dense_target(logits, nov, hist, omega, "F1", tau=8)
            torch.testing.assert_close(q.sum(1),torch.ones_like(omega),rtol=1e-8,atol=1e-10)
            require(not q.masked_select(~eligible).any(), "Teacher includes excluded items")
            with model.decoder_condition(w) if conditional else nullcontext():
                lp, ex_time, ex_peak = timed(lambda: torch.cat([exact(model,b)[:,1:] for b in parts]).double(), device)
                require(lp.logsumexp(1).abs().max() < 5e-5, "Policy mass is not one")
                p = lp.softmax(1)
                require(torch.equal(p>0, eligible), "Wrong model support")
                beam, beam_time, beam_peak = timed(lambda: torch.cat([decode(model,b,trie,decoder="beam",
                                                num_beams=args.beam,k=20)[0] for b in parts])-1, device)
                draws = sample(model, parts, trie, gen, args.draws, w)
            top = p.topk(20).indices
            stats = metrics.distribution(q,p)
            stats.update(metrics.prefix_stats(q,p,trie), **sampling_stats(draws,p,q))
            stats.update(policy_rel=(p*rel).sum(1), policy_nov=(p*nov).sum(1),
                         beam_overlap10=(beam[:,:10,None]==top[:,None,:10]).any(2).double().mean(1),
                         teacher_top10_tie_inclusive=(q.gather(1,top[:,:10])>=q.topk(10).values[:,-1:]).double().mean(1))
            if i:
                stats.update({"adj_"+k:v for k,v in metrics.change(prev,p,trie).items()})
            else:
                first = p
            if i and i == len(grid)-1:
                stats.update({"endpoint_"+k:v for k,v in metrics.change(first,p,trie).items()})
            row = metrics.avg(stats)
            row.update(metrics.avg(metrics.evaluate_ranking(top,features)))
            row.update({"beam_"+k:v for k,v in metrics.avg(metrics.evaluate_ranking(beam,features)).items()})
            row.update(name=name, teacher=info["reward"] or "F1-reference", seed=info["seed"], omega=w, checkpoint=digest, exact_s=ex_time,
                       beam_s=beam_time, exact_peak_bytes=ex_peak, beam_peak_bytes=beam_peak)
            if i:
                for k, sign in (("policy_rel",1),("policy_nov",-1),("sasrec10",1),("novelty10",-1)):
                    row[k+"_violation"] = int(sign*(row[k]-rows[-1][k]) < -1e-10)
            rows.append({k:None if isinstance(v,float) and not math.isfinite(v) else v for k,v in row.items()})
            prev=p
            print(f"{name} {i+1}/{len(grid)} exact={ex_time:.2f}s beam={beam_time:.2f}s", flush=True)
        _write(dest, rows)
        all_rows.extend(rows)
        print(name, len(rows), flush=True)
        del model
    pd.DataFrame(all_rows).to_csv(args.output/"points.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","output","cohort"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--points", type=Path, nargs="+", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--histories", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--beam", type=int, default=100)
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--seed", type=int, default=1742)
    p.add_argument("--limit", type=int)
    p.add_argument("--only", action="append", help="Repeat to select specific model names")
    args = p.parse_args()
    if args.beam<20 or min(args.draws,args.batch)<1 or (args.limit is not None and args.limit<1):
        p.error("Need beam >=20 and positive draw, batch and model counts")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    with _lock(args.output):
        run(args)
