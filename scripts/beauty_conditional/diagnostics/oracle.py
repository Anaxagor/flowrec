"""Oracle-only diagnostics on a sample of validation histories, no target labels."""

import argparse
import pathlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from scripts.mor_amazon.inputs import verify_bundle, model_from_bundle, read_json
from scripts.beauty_conditional.inputs import mapping_digest
from scripts.beauty_conditional.train import (
    teacher_scores,
    log_components,
    eligible_mask,
    unique_history,
    dense_target,
)
from scripts.beauty_conditional.evaluate import OMEGAS

ROOT = pathlib.Path("artifacts/mor_amazon_full_20261205/inputs")
K = 10
SEED = 42


@torch.inference_mode()
def inputs(dataset, n, holdout=False, intervals=False, *, root=ROOT):
    d = root / dataset
    m = verify_bundle(d)
    f = pd.read_parquet(d / "item_features.parquet")
    ai = read_json(d / "id_maps.json")["id2item"]
    assert m["dataset"] == dataset and m["exclude_observed_history"]
    assert mapping_digest(ai) == m["ordered_id2item_sha256"]
    assert f.raw_item_id.tolist() == ai[1:] and len(f) == m["catalog_items"]
    assert list(f.item_id) == list(range(1, len(ai)))
    ids = read_json(d / "semantic_ids.json")
    sid = np.array([ids[k] for k in ai[1:]], dtype="int64")
    assert sid.shape == (len(f), 4) and len(np.unique(sid, axis=0)) == len(f)
    # Offset of +1 in the tokenizer does not affect prefix grouping or order.
    checkpoint = torch.load(d / "tiger/best.pt", map_location="cpu", weights_only=True)
    sids = checkpoint["model_state_dict"]["item_semantic_ids"].numpy()
    # TIGER stores sorted raw keys. SASRec and the trie use the explicit id2item order.
    assert set(ai[1:]) <= set(ids)
    np.testing.assert_array_equal(sids, np.asarray([ids[k] for k in sorted(ai[1:])]) + 1)
    del checkpoint
    s = -np.log1p(f.pop_train.values.astype(np.float64))
    v = (1e-6 + (1.0 - 1e-6) * (s - s.min()) / np.ptp(s)).astype("float32")
    np.testing.assert_array_equal(v, f.novelty.values)
    v = torch.from_numpy(v)
    teacher = model_from_bundle(d, dataset, "sasrec", SimpleNamespace(item_vocab_size=len(ai)))
    h = pd.read_parquet(d / "validation.parquet", columns=["user_id", "history_item_ids"])
    assert len(h) == m["splits"]["validation"]["examples"] == h.user_id.nunique()
    rows = np.random.default_rng(SEED).choice(len(h), size=n, replace=False)
    if holdout:
        reserved = np.random.default_rng(SEED).choice(len(h), size=1024, replace=False)
        rows = np.random.default_rng(SEED + 1).choice(
            np.setdiff1d(np.arange(len(h)), reserved), size=n, replace=False
        )
        assert not np.intersect1d(rows, reserved).size
    if intervals:
        pool = np.arange(len(h))
        diag = np.random.default_rng(SEED).choice(pool, size=1024, replace=False)
        pool = np.setdiff1d(pool, diag)
        used = np.random.default_rng(SEED + 1).choice(pool, size=8192, replace=False)
        rows = np.random.default_rng(SEED + 2).choice(np.setdiff1d(pool, used), size=n, replace=False)
    histories = [torch.as_tensor(list(row), dtype=torch.long) for row in h.history_item_ids.iloc[rows]]
    assert min(map(len, histories)) > 0 and max(map(len, histories)) <= teacher.cfg.max_history_len

    def batches():
        for start in range(0, n, 64):
            items = torch.nn.utils.rnn.pad_sequence(histories[start : start + 64], batch_first=True)
            batch = dict(history_item_ids=items, history_mask=items.ne(0))
            hist = unique_history(batch)
            valid = eligible_mask(hist, len(f))
            scores = teacher_scores(teacher, batch)
            a, b = log_components(scores, v[None])
            if start == 0:
                q = dense_target(scores, v, hist, torch.tensor([0.5]), "F1")
                torch.testing.assert_close(((a + b) / 2).masked_fill(~valid, -torch.inf).softmax(-1), q)
            yield a.numpy(), b.numpy()[0], valid.numpy()

    if holdout:
        gold = pd.read_parquet(
            d / "validation.parquet", columns=["target_item_id"]
        ).target_item_id.to_numpy()[rows]
        return sid, batches(), gold
    return sid, batches()


def trie(sid):
    levels = []
    node = np.zeros(len(sid), dtype=np.int64)
    for col in sid.T:
        edges, node = np.unique(np.stack((node, col), axis=1), axis=0, return_inverse=True)
        par = edges[:, 0]
        levels.append((node, par, np.r_[0, np.flatnonzero(np.diff(par)) + 1]))
    return levels


def masses(q, tree):
    out = [None] * len(tree)
    y = q[:, np.argsort(tree[-1][0])]
    for k in reversed(range(len(tree))):
        out[k] = y
        y = np.add.reduceat(y, tree[k][2], axis=1)
    return out


def top(q, k):
    # All ties broken by increasing SID lexicographic order.
    pick = np.argpartition(-q, k - 1, axis=1)[:, :k]
    threshold = np.take_along_axis(q, pick, axis=1).min(axis=1)
    ties = (q == threshold[:, None]).sum(1) > 1
    if np.any(ties):
        pick[ties] = np.argsort(-q[ties], axis=1, kind="stable")[:, :k]
    return pick


def beam(levels, tree, B):
    mask = np.ones((len(levels[0]), 1), dtype=bool)
    masks = []
    for q, (_, par, _) in zip(levels, tree):
        y = np.where(mask[:, par], q, -np.inf)
        ix = top(y, min(B, y.shape[1]))
        mask = np.zeros(y.shape, dtype=bool)
        np.put_along_axis(mask, ix, True, axis=1)
        mask &= y > 0
        masks.append(mask)
    assert np.all(mask.sum(1) == B)
    return masks


def divide(x, y):
    return np.divide(x, y, out=np.zeros_like(x), where=y > 0)


def geometric(m0, m1, w, tree):
    y = np.ones((len(m0[0]), 1))
    for a, b, (_, par, first) in zip(m0, m1, tree):
        un = a ** (1 - w) * b**w
        z = np.add.reduceat(un, first, axis=1)
        y = un * divide(y, z)[:, par]
    np.testing.assert_allclose(y.sum(1), 1)
    return y


def smallest_tilt(mq, mt, tree, B, global_bound=False):
    """Minimum common extra multiplier on T under a fixed beam, up to tie breaking."""
    beta = np.zeros(len(mq[0]))
    mask = np.ones((len(beta), 1), dtype=bool)
    rows = np.arange(len(beta))
    for y, h, (_, par, _) in zip(mq[:-1], mt[:-1], tree):
        protected = h > 0
        assert np.all(~protected | mask[:, par])
        # Fill the B-|protected| remaining slots with the best unprotected siblings.
        r = B - protected.sum(1)
        assert np.all((r >= 0) & (r < B))
        losers = np.where((~protected) & mask[:, par], y, 0.0)
        best = top(losers, B)
        scores = np.take_along_axis(losers, best, axis=1)
        order = np.argsort(np.where(scores > 0, best, y.shape[1]), axis=1, kind="stable")
        best = np.take_along_axis(best, order, axis=1)
        scores = np.take_along_axis(losers, best, axis=1)
        best = np.take_along_axis(best, np.argsort(-scores, axis=1, kind="stable"), axis=1)
        bound = losers[rows, best[rows, r]]
        required = divide(bound[:, None] - y, h)
        beta = np.maximum(beta, required.max(1))
        if not global_bound:
            extra = np.zeros_like(protected)
            np.put_along_axis(extra, best, np.arange(B) < r[:, None], axis=1)
            mask = protected | (extra & (losers > 0))
        else:
            mask = np.ones_like(protected)
    return beta


def mass_tv(beta, p):
    return beta * p * (1 - p) / (1 + beta * p)


def metrics(selection, t, leaf, novelty, logS):
    result = {}
    result["recall"] = (selection & t).sum(1) / K
    result["gain"] = (selection * leaf).sum(1) / (t * leaf).sum(1)
    result["novelty"] = (selection * novelty).sum(1) / K
    result["logrel"] = (selection * logS).sum(1) / K
    return result


def diagnose(a, b, valid, w, tree, m0, m1):
    raw = np.where(valid, (1 - w) * b + w * a, -np.inf)
    q = np.exp(raw - raw.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    mq = masses(q, tree)
    leaf = mq[-1]
    near = geometric(m0, m1, w, tree)
    tv = 0.5 * np.abs(near - leaf).sum(1)
    winner = top(leaf, K)
    t = np.zeros_like(leaf, dtype=bool)
    np.put_along_axis(t, winner, True, axis=1)
    win_mass = (t * leaf).sum(1)
    mt = masses((t * leaf)[:, tree[-1][0]], tree)
    masks = beam(mq, tree, K)
    beta = smallest_tilt(mq, mt, tree, K)
    outer = smallest_tilt(mq, mt, tree, K, global_bound=True)
    assert (beta <= outer + 1.0e-10).all()
    # Test both sides of the bound, using exactly the same lexicographic ties.
    tilted = [y + (beta[:, None] + 1.0e-9) * h for y, h in zip(mq, mt)]
    assert np.array_equal(beam(tilted, tree, K)[-1], t)
    less = [y + 0.9999 * beta[:, None] * h for y, h in zip(mq, mt)]
    assert np.all(np.any(beam(less, tree, K)[-1] != t, axis=1)[beta > 1.0e-6])
    tv_tilt = mass_tv(beta, win_mass)
    # A matched-distortion baseline: the largest power with TV <= TV of the tilt.
    lo = np.ones(len(a))
    hi = np.full(len(a), 8.0)
    for _ in range(14):
        power = (lo + hi) * 0.5
        sharp = q ** power[:, None]
        sharp /= sharp.sum(1, keepdims=True)
        allowed = 0.5 * np.abs(sharp - q).sum(1) <= tv_tilt
        lo = np.where(allowed, power, lo)
        hi = np.where(allowed, hi, power)
    sharp = q ** lo[:, None]
    sharp /= sharp.sum(1, keepdims=True)
    tv_sharp = 0.5 * np.abs(sharp - q).sum(1)
    assert np.all(tv_sharp <= tv_tilt + 1e-10) and np.all(tv_tilt - tv_sharp < 0.001)
    power_mask = beam(masses(sharp, tree), tree, K)[-1]
    # Proxy objectives on the eligible leaves.
    order = np.argsort(tree[-1][0])
    novelty = np.exp(b[order] / 8)
    logS = a[:, order] / 8
    stats = {}
    for name, selection in [("exact", t), ("beam", masks[-1]), ("power", power_mask)]:
        for key, data in metrics(selection, t, leaf, novelty, logS).items():
            stats[name + "_" + key] = data
    stats["tv_global"] = mass_tv(outer, win_mass)
    stats["tv_sharp"] = tv_sharp
    stats["power_exp"] = lo
    stats["sided_check"] = beta > 1.0e-6
    stats["mass10"] = win_mass
    if w == 0.4:
        np.testing.assert_allclose(
            0.5 * np.abs(tilted[-1] / tilted[-1].sum(1, keepdims=True) - leaf).sum(1), tv_tilt, atol=2e-9
        )
    A = a - b
    dflow = masses(q * (A - (q * A).sum(1, keepdims=True)), tree)
    fisher = np.stack([(divide(d, y) * d).sum(1) for d, y in zip(dflow, mq)], axis=1)
    inc = np.diff(fisher, axis=1, prepend=0.0)
    assert np.min(inc) > -1e-10
    share = inc / fisher[:, -1:]
    np.testing.assert_allclose(inc.sum(1), (q * (A - (q * A).sum(1, keepdims=True)) ** 2).sum(1))
    result = dict(
        tv_compose=tv,
        tv_tilt=tv_tilt,
        factor=1 + beta,
        **stats,
        fisher=fisher[:, -1],
        tie=(leaf == np.take_along_axis(leaf, winner, 1).min(1)[:, None]).sum(1) > 1,
    )
    for i, (_, par, first) in enumerate(tree):
        result[f"info{i+1}"] = share[:, i]
        result[f"survival{i+1}"] = np.take_along_axis(
            masks[i], tree[i][0][np.argsort(tree[-1][0])[winner]], 1
        ).mean(1)
    return result


@torch.inference_mode()
def run(dataset, n, *, root=ROOT):
    sid, batches = inputs(dataset, n, root=root)
    tree = trie(sid)
    out = []
    start = 0
    for a, b, valid in batches:
        q0 = np.where(valid, np.exp(b), 0.0)
        q1 = np.where(valid, np.exp(a), 0.0)
        u = masses(q0 / q0.sum(1, keepdims=True), tree)
        v = masses(q1 / q1.sum(1, keepdims=True), tree)
        for w in OMEGAS[1:]:
            obs = diagnose(a, b, valid, w, tree, u, v)
            out.append(
                pd.DataFrame(dict(dataset=dataset, w=w, idx=np.arange(start, start + len(a)), **obs))
            )
        start += len(a)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", choices=("beauty", "instruments"), default="beauty")
    parser.add_argument("--users", type=int, default=1024)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    frame = run(args.dataset, args.users, root=args.root / "inputs")
    frame.to_csv(args.output, index=False, mode="x")
    print(frame.groupby("w")[["tv_compose", "beam_recall", "exact_novelty", "beam_novelty"]].mean())
