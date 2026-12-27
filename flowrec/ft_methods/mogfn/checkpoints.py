"""Atomic checkpoint rotation and deterministic within-epoch recovery."""
import json
from pathlib import Path
import shutil
import torch

from flowrec.evaluation.topk_recommendations import sha256_file


def save_best(source, dest, digest):
    if sha256_file(source) != digest:
        raise RuntimeError("Selected weights differ from their validation checkpoint")
    tmp = dest.with_suffix(".pt.tmp")
    shutil.copyfile(source, tmp)
    tmp.replace(dest)


def capture_progress(model, opt, policy_rng, device, meta, epoch, step, lam, pos, seen):
    device = torch.device(device)
    return dict(model=model.state_dict(), optimizer=opt.state_dict(), meta=meta, epoch=epoch,
                step=step, lambda_aux=lam, pos=pos, seen=seen, rng=torch.get_rng_state(),
                device=device.type, cuda=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
                policy_rng=policy_rng.get_state() if policy_rng is not None else None)


def resume_progress(file, log, model, opt, policy_rng, device, meta, epoch, step, lam, batches):
    if not file.exists():
        return 0, 0
    saved = torch.load(file, map_location="cpu", weights_only=True)
    pos = saved["pos"]
    if (saved["meta"] != meta or saved["lambda_aux"] != lam or
            saved["device"] != torch.device(device).type):
        raise RuntimeError("Incompatible partial checkpoint")
    if saved["epoch"] == epoch - 1 and saved["step"] <= step:
        return 0, 0  # last.pt was committed before the previous partial was retired
    if (saved["epoch"] != epoch or not 0 < pos < len(batches) or saved["step"] != step + pos
            or saved["seen"] != sum(map(len, batches[:pos]))):
        raise RuntimeError("Partial checkpoint does not match the batch schedule")
    # Discard only the uncommitted suffix, including a possible truncated JSON row.
    with Path(log).open("r+b") as f:
        for i in range(1, pos+1):
            row = json.loads(f.readline())
            if (row["epoch"], row["batch"], row["step"]) != (epoch, i, step+i):
                raise RuntimeError("Partial log does not match the optimizer snapshot")
        f.truncate(f.tell())
    model.load_state_dict(saved["model"])
    opt.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng"])
    if saved["cuda"] is not None:
        torch.cuda.set_rng_state(saved["cuda"], device)
    if policy_rng is not None:
        policy_rng.set_state(saved["policy_rng"])
    return pos, saved["seen"]
