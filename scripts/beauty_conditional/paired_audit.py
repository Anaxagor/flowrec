"""After BOTH best checkpoints are fixed, evaluate the other validation users once."""

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scripts.beauty_conditional.rt_model import RTConditionalTiger, evaluate_grid
from scripts.beauty_conditional.pareto_pilot import evaluate
from scripts.beauty_conditional.train import ConditionalTiger, _write
from flowrec.evaluation.topk_recommendations import sha256_file

# Match the entropy of the baseline on the original 512 calibration histories.
EXP_T = 1.2634142938165145


def verify_validation(source):
    digest = sha256_file(source)
    if digest != "6f4a775ad687a25060b4f4492d25710d5fb6feb0434f1b3540b18690fa72f10a":
        raise ValueError("The frozen audit partition requires the original Beauty validation order")
    return digest


def split_index(n=22363):
    if n != 22363:
        raise ValueError("This partition is specific to the Beauty 2014 pilot")
    pilot = np.random.default_rng(42).choice(n, 512, replace=False)
    rest = np.random.default_rng(42).permutation(np.setdiff1d(np.arange(n), pilot))
    return np.r_[pilot, rest[:10670]], rest[10670:]


def mixture(nd, nov):
    """Cover both vertices and two-point intersections of the NDCG constraint."""
    n = len(nd)
    floor = 0.95 * nd[0]
    eye = np.eye(n)
    feasible = [eye[i] for i in range(n) if nd[i] >= floor]
    for i in range(n):
        for j in range(n):
            if nd[i] < floor < nd[j]:
                t = (nd[j] - floor) / (nd[j] - nd[i])
                feasible.append(t * eye[i] + (1 - t) * eye[j])
    return max(feasible, key=lambda w: (w @ nov, w @ nd))


@torch.inference_mode()
def audit_selected(inputs, raw, pop, out, config, finished, tune, audit, device, root):
    import copy

    source = root / "inputs/beauty/validation.parquet"
    digest = verify_validation(source)
    val = pd.read_parquet(source)
    uid = pd.Index(val.raw_user_id.astype(str))
    assert uid.is_unique and len(uid) == 22363
    assert len(finished) == 2 and len(np.intersect1d(tune, audit)) == 0
    grid = config["omega_validation"]
    assert grid == [0, 0.25, 0.5, 0.75, 1]
    result = out / "paired"
    result.mkdir(exist_ok=True)
    stats = []

    def measured(row, idx):
        path = Path(row["directory"])
        assert (
            row["history_policy"] == "exclude_observed_history"
            and row["beam_normalization"] == "eligible_children"
        )
        assert row["input_manifest_sha256"] == inputs.manifest_sha256
        users = pd.read_parquet(path / "users.parquet").set_index("user_id")
        assert users.index.is_unique and len(users) == len(idx)
        frame = users.loc[uid[idx]]
        a = frame[["ndcg", "novelty"]].to_numpy(dtype=float)
        rec = pd.read_parquet(
            path / "recommendations.parquet", columns=["user_id", "rank", "item_id", "in_history"]
        )
        assert not rec.in_history.any()
        top = rec.pivot(index="user_id", columns="rank", values="item_id").loc[uid[idx]].to_numpy(dtype=int)
        assert top.shape == (len(idx), 10) and np.all(np.diff(np.sort(top, axis=1), axis=1) > 0)
        gold = val.target_item_id.to_numpy()[idx, None]
        dcg = ((top == gold) / np.log2(np.arange(2, 12))).sum(1)
        nov = inputs.novelty.detach().cpu().double().numpy()[top].mean(1)
        np.testing.assert_allclose(a[:, 0], dcg, rtol=0, atol=2e-7)
        np.testing.assert_allclose(a[:, 1], nov, rtol=0, atol=2e-7)
        np.testing.assert_allclose(a.mean(0), [row["ndcg"], row["novelty"]], rtol=0, atol=2e-7)
        stats.append(
            dict(
                partition="tune" if idx is tune else "audit",
                checkpoint=row["checkpoint"],
                omega=row["omega"],
                n=len(idx),
                coverage10=len(np.unique(top)) / 12101,
                ndcg10=dcg.mean(),
                novelty10=nov.mean(),
            )
        )
        return np.stack((dcg, nov), axis=1)

    initial = json.loads((out / "initial/validation-0.json").read_text())
    tr = [measured(initial, tune)]
    frozen = {}
    for run in finished:
        tag = run["meta"]["reward"]
        best = run["best"]
        points = best["validation"]["points"]
        assert [x["omega"] for x in points] == grid
        ck = out / "seed-42" / (tag + "_prefix_ce") / "best.pt"
        digest_ck = sha256_file(ck)
        assert all(r["checkpoint"] == digest_ck for r in points)
        assert run["meta"]["config"] == sha256_file(out / "config.json")
        values = [measured(r, tune) for r in points]
        tr.extend(values)
        means = np.stack([tr[0], *values]).mean(axis=1)
        w = mixture(means[:, 0], means[:, 1])
        frozen[tag] = dict(
            epoch=best["epoch"],
            epochs=run["epochs"],
            lambda_aux=run["lambda_aux"],
            checkpoint=digest_ck,
            weights=w.tolist(),
            tune=(w @ means).tolist(),
        )
    assert list(frozen) == ["F1", "exp"]
    frozen_path = result / "frozen.json"
    if frozen_path.exists():
        assert frozen == json.loads(frozen_path.read_text())
    else:
        _write(frozen_path, frozen)
    batches = DataLoader(
        raw.dataset, sampler=audit.tolist(), batch_size=512, collate_fn=raw.collate_fn, num_workers=0
    )
    base = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False).to(device).eval()
    ar = [
        measured(
            evaluate(inputs, base, batches, pop, result / "initial", 0, "SFT-" + inputs.manifest_sha256),
            audit,
        )
    ]
    del base
    for run in finished:
        tag = run["meta"]["reward"]
        ck = out / "seed-42" / (tag + "_prefix_ce") / "best.pt"
        state = torch.load(ck, map_location="cpu", weights_only=True)
        assert state["epoch"] == frozen[tag]["epoch"] and state["meta"] == run["meta"]
        model = RTConditionalTiger(inputs.model, **config["architecture"]).to(device).eval()
        model.load_state_dict(state["model"], strict=True)
        points = evaluate_grid(
            inputs,
            model,
            batches,
            run=tag,
            split="validation",
            checkpoint=ck,
            output_dir=result,
            omegas=grid,
            decoders=("beam",),
            normalized=True,
        )
        ar.extend(measured(r, audit) for r in points)
        del state, model
    table = np.full((22363, 11, 2), np.nan)
    table[tune] = np.stack(tr, axis=1)
    table[audit] = np.stack(ar, axis=1)
    assert np.isfinite(table).all()
    np.savez_compressed(
        result / "users.npz", ndcg=table[:, :, 0], novelty=table[:, :, 1], tune=tune, audit=audit
    )
    _write(
        result / "audit.json",
        dict(
            validation_sha256=digest,
            grid=grid,
            frozen=frozen,
            stats=stats,
            data_hash=sha256_file(result / "users.npz"),
            config_hash=sha256_file(out / "config.json"),
        ),
    )
    print("PAIRED AUDIT FINISHED", flush=True)
