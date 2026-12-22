"""Paired one-seed Beauty experiment. Checkpoint selection uses sampled validation HV."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.classic_full import (
    BATCH, GRID, MAX_EPOCHS, MIN_EPOCHS, MONITOR, PATIENCE, SEEDS, epoch_rows,
    epoch_seeds, select_epoch, stopping,
)
from scripts.beauty_conditional.sequential_front import K, build_band
from scripts.beauty_conditional.slate_evaluate import evaluate
from scripts.beauty_conditional.slate_model import SlateTiger, losses
from scripts.beauty_conditional.train import EligibleTrie, _indices, _move, _norm, _write
from scripts.mor_amazon.inputs import EXPECTED, load_inputs
from scripts.mor_amazon.train import BASE_LR, _lock, _save

SEED, DRAW_SEED = SEEDS[0], 271828
CONTEXTS = ("conditional", "rank_only")


def selection_rows(history):
    # Reuse the exact historical stopping/selection rules with sampled metrics.
    return [dict(beam_hv=h["hv"], beam_tail_ndcg=h["tail_ndcg"], epoch=h["epoch"]) for h in history]


def cell(cfg, inputs, collate, trie, bands, val, path, context, initial_hv):
    device = trie.tokens.device
    path.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model = SlateTiger(inputs.model, context).to(device).eval()
    params = list(model.parameters())
    if not all(p.requires_grad for p in params):
        raise RuntimeError("Frozen backbone")
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    meta = dict(context=context, seed=SEED, config=sha256_file(path.parent / "config.json"))
    n = cfg["train_rows"]

    def loss_pair(idx, check=False):
        data = collate(idx.tolist())
        if not torch.equal(data["example_indices"], idx):
            raise RuntimeError("Row index mismatch")
        b = _move(data, device)
        b["omega"] = torch.rand(len(idx), device=device)
        u = torch.rand(len(idx), K, device=device, dtype=torch.double)
        rows = idx.to(device)
        return losses(model, trie, b, tuple(x[rows] for x in bands[0][:3]), u, check)

    history = []
    latest = path / "last.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise RuntimeError("Checkpoint mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, lam = state["history"], state["lambda_aux"]
        del state
    else:
        norms = []
        torch.manual_seed(cfg["calibration_seed"])
        for idx in _indices(n, cfg["batch_size"], cfg["calibration_batches"], cfg["calibration_seed"]):
            sft, ce = loss_pair(idx, check=True)
            # The rank offset participates only in the auxiliary decoder.
            norms.append(dict(sft=_norm(sft, [p for p in params if p is not model.rank_offset], True),
                              aux=_norm(ce, params)))
            del sft, ce
        lam = cfg["rho"] * sum(x["sft"] for x in norms) / sum(x["aux"] for x in norms)
        _write(path / "calibration.json", dict(norms=norms, lambda_aux=lam, rho=cfg["rho"]))
    print("train", context, "lambda", lam, "completed epochs", len(history), flush=True)
    while not (len(history) >= 1 if cfg["smoke"] else stopping(selection_rows(history), initial_hv)):
        epoch = len(history) + 1
        torch.manual_seed(epoch_seeds(SEED, epoch)[1])
        batches = epoch_rows(n, SEED, epoch)
        if cfg["batch_size"] != BATCH:
            batches = batches[0].split(cfg["batch_size"])
        start = time.monotonic()
        seen = 0
        with (path / f"epoch-{epoch}.jsonl").open("w", buffering=1) as log:
            for j, idx in enumerate(batches, 1):
                opt.zero_grad(set_to_none=True)
                sft, ce = loss_pair(idx)
                total = sft + lam * ce
                total.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"], error_if_nonfinite=True)
                opt.step()
                seen += len(idx)
                stats = dict(epoch=epoch, batch=j, seen=seen, sft=sft.item(), auxiliary=ce.item(),
                             grad=norm.item(), loss=total.item(), seconds=time.monotonic()-start)
                print(json.dumps(stats, allow_nan=False), file=log)
                if j == 1 or j % 32 == 0 or seen == n:
                    print(context, stats, flush=True)
        if seen != n:
            raise RuntimeError("Incomplete epoch")
        elapsed = time.monotonic() - start
        row, dump = evaluate(model, trie, val, bands[1], inputs, DRAW_SEED)
        row.update(epoch=epoch, train_rows=seen, batches=len(batches), train_seconds=elapsed,
                   validation_seconds=time.monotonic()-start-elapsed)
        history.append(row)
        best = select_epoch(selection_rows(history))["epoch"]
        state = dict(model=model.state_dict(), meta=meta, epoch=epoch, lambda_aux=lam)
        if best == epoch:
            _save(path / "best.pt", state)
            np.savez_compressed(path / "best-validation.npz", **dump)
        _save(latest, dict(state, history=history, optimizer=opt.state_dict()))
        _write(path / "history.json", history)
        p = row["points"][len(GRID)//2]
        print("validated", context, epoch, "HV", row["hv"], "best epoch", best,
              "front_2_10@.5", p["front_2_10"], "supported_2_10@.5", p["supported_2_10"],
              "seconds", time.monotonic()-start, flush=True)
    best = select_epoch(selection_rows(history))["epoch"]
    checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["meta"] != meta or checkpoint["epoch"] != best:
        raise RuntimeError("Best epoch mismatch")
    model.load_state_dict(checkpoint["model"])
    forced, _ = evaluate(model, trie, val, bands[1], inputs, DRAW_SEED, grid=(.5,), force_first=True)
    result = dict(meta=meta, best=history[best-1], epochs=len(history), lambda_aux=lam,
                  checkpoint=sha256_file(path / "best.pt"), forced_start=forced)
    _write(path / "result.json", result)
    return result


def run(args):
    device, out = args.device, args.output
    inputs = load_inputs("beauty", "tiger", args.root)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    loader = inputs.dm.val_dataloader()
    if (len(loader.dataset), len(inputs.tokens), len(dataset)) != EXPECTED["beauty"]:
        raise ValueError("Unexpected split")
    n, size, batch = len(dataset), len(loader.dataset), BATCH
    if args.smoke:
        n, size, batch = (BATCH+7, 96, BATCH) if device == "cuda" else (51, 8, 32)
    cfg = dict(dataset="beauty", backbone="tiger", input_manifest=inputs.manifest_sha256, seed=SEED,
               contexts=list(CONTEXTS), reward="Integrated, one shared latent ray", sampled_trajectories=1,
               objective="SFT + lambda * Prefix CE", gold_role="sft_only", clip=.5, lr=BASE_LR["tiger"],
               optimizer="AdamW", weight_decay=.01, dropout=False, rho=1., batch_size=batch,
               calibration_seed=1742, calibration_batches=1 if args.smoke else 5, k=K, rank_weights="uniform",
               injection="output_concat", encoding="raw", rank_offset="zero init, positions 2..10",
               train_rows=n, validation_rows=size, min_epochs=MIN_EPOCHS, patience=PATIENCE, max_epochs=MAX_EPOCHS,
               monitor=MONITOR, improvement=0., omega_train="uniform per history", omega_validation=list(GRID),
               validation_batch_size=1024, sampling_seed=DRAW_SEED, temperature=1., split="validation",
               decoder="ancestral eligible SID tokens, no repetition", smoke=args.smoke,
               source={p.name:sha256_file(p) for p in sorted(Path(__file__).parent.glob("*slate*.py"))})
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != cfg:
        raise RuntimeError("Mixed study configuration")
    _write(out / "config.json", cfg)
    print("config", cfg, flush=True)
    inputs.teacher.to(device).eval().requires_grad_(False)
    trie = EligibleTrie(inputs.tokens, device)
    val = list(DataLoader(loader.dataset, sampler=range(size), collate_fn=loader.collate_fn,
                          batch_size=cfg["validation_batch_size"], num_workers=0))

    def ordered_training():
        for i in range(0, n, 512):
            idx = list(range(i, min(i+512, n)))
            data = collate(idx)
            if data["example_indices"].tolist() != idx:
                raise RuntimeError("Unordered training cache")
            yield data

    _write(out / "status.json", dict(current="building_bands", completed=[]))
    bands = (build_band(inputs, ordered_training(), n, device), build_band(inputs, val, size, device))
    # With no rank offsets and an independent per-item decoder this is precisely masked SFT.
    base = SlateTiger(inputs.model, "rank_only").to(device).eval()
    initial, _ = evaluate(base, trie, val, bands[1], inputs, DRAW_SEED, grid=(.5,))
    _write(out / "initial.json", initial)
    print("sampled initial SFT validation HV", initial["hv"], flush=True)
    del base
    finished = []
    for context in CONTEXTS:
        path = out / f"seed-{SEED}-{context}"
        _write(out / "status.json", dict(current=context, completed=finished))
        if not (path / "result.json").exists():
            cell(cfg, inputs, collate, trie, bands, val, path, context, initial["hv"])
        record = json.loads((path / "result.json").read_text())
        if record["checkpoint"] != sha256_file(path / "best.pt"):
            raise RuntimeError("Invalid selected weights")
        finished.append(context)
    _write(out / "status.json", dict(current=None, completed=finished))
    if device == "cuda":
        print("peak GPU GiB", torch.cuda.max_memory_allocated() / 2**30, flush=True)
    print("Complete", finished, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    with _lock(args.output):
        run(args)
