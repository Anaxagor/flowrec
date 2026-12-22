"""Measure single-history serving and whole-preference-grid wall time on one warmed GPU."""
import argparse
import fcntl
import hashlib
from importlib.metadata import version
import json
import platform
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from scripts.beauty_conditional.evaluate import ALPHAS, OMEGAS, _write_json
from scripts.beauty_conditional.train import EligibleTrie, _move, eligible_mask, teacher_scores, unique_history
from .controls import exhaustive, tilted_top
from .inputs import DEFAULT_ROOT, load_inputs, sha256_file
from .models import condition, decode, make_student
from .train import FIXED, METHODS, interpolate

FROZEN = ("SFT_frozen", "B0b_raw", "B0b_v005", "B0b_sastilt", "B0_exact_v005", "B0_exact_raw")
ALL = (*FROZEN, *METHODS, *FIXED, "soup")
QUERY_COUNT = 6


def read(path):
    return json.loads(path.read_text())


def wkey(w):
    return "none" if w is None else f"{w:g}"


def timing_path(cell, method, seed, split, decoder):
    return cell / "latency" / method / ("frozen" if seed is None else f"seed-{seed}") / split / f"{decoder}.json"


def serving_grids(method):
    if method == "SFT_frozen":
        return {"singleton": (None,)}
    if method in FIXED:
        return {"fixed": (FIXED[method],)}
    grids = {"matched_6": OMEGAS}
    if method == "B0b_raw":
        grids["standard_7"] = tuple(sorted(1 - alpha/8 for alpha in ALPHAS))
    return grids


def gpu_identity(device):
    props = torch.cuda.get_device_properties(device)
    uuid = str(getattr(props, "uuid", "") or "")
    if not uuid:
        # Without a CUDA UUID, only a one-device SMI inventory gives an unambiguous physical match.
        lines = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                        text=True).strip().splitlines()
        if len(lines) != 1:
            raise RuntimeError("CUDA did not expose a UUID and the visible GPU is ambiguous")
        uuid = lines[0].strip()
    return dict(uuid=uuid, name=props.name, host=platform.node(), cuda=str(torch.version.cuda),
                torch=str(torch.__version__), transformers=version("transformers"), capability=[props.major, props.minor],
                memory_bytes=props.total_memory, matmul_precision=torch.get_float32_matmul_precision(),
                allow_tf32=torch.backends.cuda.matmul.allow_tf32)


def queries(dm, split, device):
    data = dm.val_dataset if split == "validation" else dm.test_dataset
    frame = data.examples
    length = frame.history_item_ids.map(len).to_numpy()
    order = np.lexsort((np.arange(len(frame)), length))
    rows = order[np.linspace(0, len(frame)-1, QUERY_COUNT).round().astype(int)]
    if len(set(rows)) != QUERY_COUNT:
        raise ValueError("Six distinct official query histories are required")
    collate = dm._make_collator()
    result = []
    for row in rows.tolist():
        batch = _move(collate([data[row]]), device)
        # Serving inputs are complete before timing. Gold labels never enter a serving call.
        batch = {k:v for k,v in batch.items() if k.startswith("history_") or k == "user_ids"}
        info = dict(row=row, user_id=str(dm.id2user[batch["user_ids"].item()]), history_len=int(length[row]))
        result.append((info, batch))
    return result


def load_selected(cell, method, seed, inputs):
    run = cell / "runs" / method / f"seed-{seed}"
    complete = read(run / "complete.json")
    config = read(run / "config.json")
    expected = dict(method=method, dataset=cell.parent.name, backbone=cell.name, seed=seed,
                    input_manifest_sha256=inputs.manifest_sha256)
    if any(config.get(k) != v for k,v in expected.items()):
        raise ValueError(f"Selected model identity differs: {run}")
    checkpoint = run / "best.pt"
    digest = sha256_file(checkpoint)
    if digest != complete["checkpoint_sha256"] or digest != read(run / "selection.json")["checkpoint_sha256"]:
        raise ValueError(f"Selection receipt differs: {run}")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["config"] != config or saved["epoch"] != complete["best_epoch"]:
        raise ValueError(f"Checkpoint config or epoch differs: {run}")
    return saved["model"], digest


def serving_models(inputs, cell, method, seed, device, levels):
    if method in FROZEN:
        return {None: inputs.model.to(device).eval()}, {wkey(w):inputs.manifest_sha256 for w in levels}
    if method == "soup":
        receipt = read(cell / "runs/soup" / f"seed-{seed}" / "complete.json")
        left, lsha = load_selected(cell,"F_w0",seed,inputs)
        right, rsha = load_selected(cell,"F_w1",seed,inputs)
        if receipt["endpoint_sha256"] != [lsha,rsha] or receipt["input_manifest_sha256"] != inputs.manifest_sha256:
            raise ValueError("Soup endpoints differ from completed evaluation")
        models, digests = {}, {}
        # Deploy one model per requested preference. Interpolation is an offline preparation step.
        for w in levels:
            model = make_student(inputs.model, conditioned=False)
            names = {k for k,_ in model.named_parameters(remove_duplicate=False)}
            model.load_state_dict(interpolate(left,right,w,names))
            models[w] = model.to(device).eval()
            digests[wkey(w)] = hashlib.sha256(json.dumps([lsha,rsha,w]).encode()).hexdigest()
        return models, digests
    state, digest = load_selected(cell,method,seed,inputs)
    model = make_student(inputs.model, conditioned=method not in FIXED)
    model.load_state_dict(state, strict=True)
    return {None:model.to(device).eval()}, {wkey(w):digest for w in levels}


def serve(models, teacher, novelty, trie, batch, method, decoder, levels, rngs):
    if method.startswith("B0"):
        model = models[None]
        sas = None
        if method.startswith("B0_exact"):
            scores = exhaustive(model,batch,trie)
            ids = torch.arange(1,trie.n+1,device=scores.device).expand_as(scores)
        else:
            ids, scores = decode(model,batch,trie,decoder="beam",k=100,normalized=True)
            if method == "B0b_sastilt":
                logits = teacher_scores(teacher,batch).double().masked_fill(
                    ~eligible_mask(unique_history(batch),trie.n),-torch.inf)
                sas = logits.gather(1,ids-1) - logits.logsumexp(1,keepdim=True)
        kind = method.rsplit("_",1)[1]
        return [tilted_top(ids,scores,novelty,w,kind,sas) for w in levels]
    output = []
    for w in levels:
        model = models[w] if method == "soup" else models[None]
        value = torch.full((1,), 1. if w is None else w, device=novelty.device, dtype=torch.float32)
        with condition(model,value):
            ids,_ = decode(model,batch,trie,decoder=decoder,k=10,generator=rngs[w],normalized=True)
        output.append(ids)
    return output


def time_call(call, levels, batch, device, rng_seed):
    # Each preference's sampling stream is identical between independent and shared-grid requests.
    rngs = {w:torch.Generator(device=device).manual_seed(rng_seed) for w in levels}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter_ns()
    ids = torch.cat(call(batch, levels, rngs), dim=0).cpu()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = (perf_counter_ns()-start)*1e-9
    seen = batch["history_item_ids"][batch["history_mask"].bool()].detach().cpu()
    if (tuple(ids.shape) != (len(levels),10) or (ids <= 0).any() or
            (ids.sort(dim=1).values.diff(dim=1)==0).any() or torch.isin(ids,seen).any()):
        raise ValueError("Incomplete or duplicated result from timed serving")
    return elapsed, ids


def measure(call, query_batches, grids, levels, device, rounds=1):
    if len(query_batches) != QUERY_COUNT or rounds < 1:
        raise ValueError("Expected six queries and at least one measured round")
    for _, batch in query_batches:
        if batch["history_item_ids"].size(0) != 1 or batch["user_ids"].numel() != 1:
            raise ValueError("A timing request must contain exactly one history")
    _,warm = query_batches[0]
    time_call(call, (levels[0],), warm, device, 42)
    for group in grids.values():
        time_call(call,group,warm,device,42)
    samples = []
    for round_id in range(rounds):
        for ix,(query,batch) in enumerate(query_batches):
            rng_seed = 42 + QUERY_COUNT * round_id + ix
            singles, returned = {}, {}
            # Rotate preference order over queries to avoid a fixed cold-to-hot ordering.
            pivot = (ix+round_id) % len(levels)
            for w in levels[pivot:]+levels[:pivot]:
                seconds, ids = time_call(call,(w,),batch,device,rng_seed)
                singles[wkey(w)] = seconds
                returned[wkey(w)] = ids[0]
            grids_elapsed = {}
            for name,group in grids.items():
                seconds, ids = time_call(call,group,batch,device,rng_seed)
                if not torch.equal(ids,torch.stack([returned[wkey(w)] for w in group])):
                    raise ValueError(f"Independent requests and timed {name} grid disagree")
                grids_elapsed[name] = seconds
            samples.append(dict(row=query["row"],round=round_id,single_seconds=singles,grid_seconds=grids_elapsed))
    return samples


def validate_measurement(record):
    identity = record["identity"]
    samples = record["samples"]
    rows = [q["row"] for q in identity["queries"]]
    groups = serving_grids(identity["method"])
    points = set(identity["checkpoints"])
    wanted = {(row,r) for row in rows for r in range(identity["rounds"])}
    if (identity["schema"] != 1 or identity["batch_size"] != 1 or identity["rounds"] < 1
        or not identity["gpu"]["uuid"] or not identity["warmup"] or len(rows) != QUERY_COUNT or len(set(rows)) != QUERY_COUNT
        or len({q["user_id"] for q in identity["queries"]}) != QUERY_COUNT
        or len(samples) != len(wanted) or {(s["row"],s["round"]) for s in samples} != wanted):
        raise ValueError("Invalid batch-one measurement provenance or query population")
    for s in samples:
        times = [*s["single_seconds"].values(), *s["grid_seconds"].values()]
        if (set(s["single_seconds"]) != points or set(s["grid_seconds"]) != set(groups)
                or not all(np.isfinite(t) and t>0 for t in times)):
            raise ValueError("Incomplete elapsed times in latency receipt")


def report_latency(cell, method, seed, split, decoder, omega, checkpoint, digest):
    path = timing_path(cell,method,seed,split,decoder)
    if not path.exists():
        return {}
    record = read(path)
    validate_measurement(record)
    ident = record["identity"]
    expected = dict(dataset=cell.parent.name,backbone=cell.name,method=method,seed=seed,
                    split=split,decoder=decoder,input_manifest_sha256=digest)
    if any(ident.get(k)!=v for k,v in expected.items()) or ident["checkpoints"].get(wkey(omega))!=checkpoint:
        raise ValueError(f"Latency and evaluation provenance disagree: {path}")
    if read(cell.parent/"latency_device.json")["uuid"] != ident["gpu"]["uuid"]:
        raise ValueError(f"Latency receipts were captured on different physical GPUs: {path}")
    samples = record["samples"]
    seconds = [s["single_seconds"][wkey(omega)] for s in samples]
    return dict(single_query_seconds=median(seconds),single_query_p95_seconds=float(np.percentile(seconds,95)),
                latency_gpu_uuid=ident["gpu"]["uuid"],latency_gpu=ident["gpu"]["name"],latency_receipt=str(path.relative_to(cell)),
                latency_queries=QUERY_COUNT,latency_rounds=ident["rounds"],
                **{f"serving_grid_seconds_{g}":median([s["grid_seconds"][g] for s in samples])
                   for g in serving_grids(method)})


@torch.inference_mode()
def run(root, dataset, backbone, methods=None, seeds=(42,43,44), splits=("test","validation"),
        decoders=("beam","sample"), rounds=1, device="cuda:0"):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Published serving latency requires a CUDA GPU")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    gpu = gpu_identity(device)
    cell = Path(root).resolve() / dataset / backbone
    if not cell.is_dir():
        raise FileNotFoundError(cell)
    dataset_dir = cell.parent
    # Serialize auxiliary measurements even if two cell commands start on the same rental.
    with (dataset_dir/".latency.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        machine = dataset_dir / "latency_device.json"
        if machine.exists():
            if read(machine)["uuid"] != gpu["uuid"]:
                raise ValueError("Dataset timing series already belongs to a different physical GPU")
        inputs = load_inputs(dataset,backbone,root=root)
        trie = EligibleTrie(inputs.tokens,device)
        novelty = inputs.novelty.to(device)
        query_sets = {s:queries(inputs.dm,s,device) for s in splits}
        repository = Path(__file__).resolve().parents[2]
        sources = ("scripts/mor_amazon/latency.py", "scripts/mor_amazon/models.py", "scripts/mor_amazon/controls.py",
                   "scripts/mor_amazon/train.py", "scripts/beauty_conditional/evaluate.py",
                   "scripts/beauty_conditional/train.py", "scripts/beauty_conditional/rt22_model.py",
                   "flowrec/models/tiger.py", "flowrec/models/gpt2.py")
        code = {name:sha256_file(repository/name) for name in sources}
        manifest = read(Path(root)/"inputs"/dataset/"manifest.json")
        for method in (methods or ALL):
            grids = serving_grids(method)
            levels = list(dict.fromkeys(w for group in grids.values() for w in group))
            if (dataset,backbone,method) == ("beauty","tiger","M1_vargrad_self"):
                levels.append(.5)
            for seed in ((None,) if method in FROZEN else seeds):
                if seed is not None and not (cell/"runs"/method/f"seed-{seed}"/"complete.json").is_file():
                    continue
                models, checkpoints = serving_models(inputs,cell,method,seed,device,levels)
                teacher = inputs.teacher.to(device).eval() if method == "B0b_sastilt" else None
                for dec in decoders:
                    if method.startswith("B0") and dec != "beam":
                        continue
                    for split,batches in query_sets.items():
                        identity = dict(schema=1,dataset=dataset,backbone=backbone,method=method,seed=seed,
                            split=split,decoder=dec,input_manifest_sha256=inputs.manifest_sha256,
                            checkpoints=checkpoints,sft_sha256=manifest["sha256"][f"{backbone}/best.pt"],
                            sasrec_sha256=manifest["sha256"]["sasrec/best.pt"] if teacher is not None else None,
                            gpu=gpu,code_sha256=code,queries=[q for q,_ in batches],rounds=rounds,batch_size=1,
                            warmup="One standalone and one complete request for each grid before measurement",
                            timed_interval="GPU-resident history to CPU top-10 IDs; synchronized perf_counter_ns",
                            grid_reuse=("shared eligible full-catalog scores" if method.startswith("B0_exact") else
                                        "shared Beam-100 and optional SASRec" if method.startswith("B0b") else
                                        "one resident-model decode per preference"))
                        path = timing_path(cell,method,seed,split,dec)
                        if path.is_file():
                            existing = read(path)
                            if existing["identity"] != identity:
                                raise ValueError(f"Existing latency measurement differs: {path}")
                            validate_measurement(existing)
                            continue
                        def call(batch, group, rngs):
                            return serve(models,teacher,novelty,trie,batch,method,dec,group,rngs)
                        record = dict(identity=identity,samples=measure(call,batches,grids,levels,device,rounds))
                        validate_measurement(record)
                        path.parent.mkdir(parents=True,exist_ok=True)
                        if not machine.exists():
                            _write_json(machine,gpu)
                        _write_json(path,record)
                        print(path,flush=True)
                del models


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT_ROOT)
    p.add_argument("--dataset",choices=("beauty","instruments"),required=True)
    p.add_argument("--backbone",choices=("tiger","gpt2"),required=True)
    p.add_argument("--methods",choices=ALL,nargs="+")
    p.add_argument("--seeds",type=int,choices=(42,43,44),nargs="+",default=(42,43,44))
    p.add_argument("--splits",choices=("validation","test"),nargs="+",default=("test","validation"))
    p.add_argument("--decoders",choices=("beam","sample"),nargs="+",default=("beam","sample"))
    p.add_argument("--rounds",type=int,default=1)
    p.add_argument("--device",default="cuda:0")
    run(**vars(p.parse_args()))
