"""Beauty LOO decoding, single-pass exports and paired evaluation (internal item IDs)."""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from flowrec.evaluation.topk_recommendations import TopKRecommendationWriter, sha256_file

TEMPERATURES = (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5)
ALPHAS = (0, 0.25, 0.5, 1, 2, 4, 8)
OMEGAS = (0, 0.2, 0.4, 0.6, 0.8, 1)


class SIDTrie:
    """Dense outgoing edge lists per prefix. Leaves map to dataset item IDs 1..N."""

    def __init__(self, tokens, device):
        catalog = np.asarray(tokens.detach().cpu(), dtype=np.int64)
        if catalog.ndim != 2 or not len(catalog):
            raise ValueError("Empty or malformed SID table")

        def tensor(a):
            return torch.as_tensor(a, device=device)

        self.children, self.edge_tokens, self.sizes, self.paths = [], [], [], []
        parents = np.zeros(len(catalog), dtype=np.int64)
        for depth in range(catalog.shape[1]):
            edges, inverse, counts = np.unique(
                np.stack((parents, catalog[:, depth]), axis=1),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            widths = np.bincount(edges[:, 0])
            shape = (len(widths), int(widths.max()))
            children = np.full(shape, -1, dtype=np.int64)
            labels = np.zeros(shape, dtype=np.int64)
            positions = np.arange(len(edges)) - np.repeat(widths.cumsum() - widths, widths)
            children[edges[:, 0], positions] = np.arange(len(edges))
            labels[edges[:, 0], positions] = edges[:, 1]
            self.children.append(tensor(children))
            self.edge_tokens.append(tensor(labels))
            self.sizes.append(tensor(counts))
            self.paths.append(tensor(np.r_[0, inverse]))
            parents = inverse
        if len(edges) != len(catalog):
            raise ValueError("Distinct items share a SID")
        self.leaf_items = tensor(np.argsort(parents) + 1)

    def eligible(self, depth, children, excluded):
        # Count blocked leaves below each *visited* edge. The static trie is shared;
        # per-user state consists only of history and earlier recommendations.
        blocked = self.paths[depth][excluded].masked_fill(excluded == 0, -2).sort(1).values
        flat = children.flatten(1)
        n_blocked = torch.searchsorted(blocked, flat, right=True) - torch.searchsorted(
            blocked, flat
        )
        return (children >= 0) & (self.sizes[depth][children] > n_blocked.reshape_as(children))


def _logits(model, encoded, prefixes):
    hidden, mask = encoded
    batch, width, length = prefixes.shape
    # T5 uses relative position bias. Ten independent beams can share one copy
    # of the history K/V projection: isolate their causal attention blocks and
    # keep the within-beam relative distances unchanged.
    pack = 10 if width % 10 == 0 else 1
    groups = width // pack
    if groups > 1:
        hidden = hidden.repeat_interleave(groups, dim=0)
        mask = mask.repeat_interleave(groups, dim=0)
    self_mask = None
    has_prompt = getattr(model, "injection", None) == "decoder_token"
    if pack > 1:
        # Each independent beam has its own prompt, invisible to SID scoring.
        span = length + int(has_prompt)
        pos = torch.arange(pack * span, device=prefixes.device)
        allowed = (pos[:, None] // span == pos[None, :] // span) & (
            pos[:, None] >= pos[None, :]
        )
        self_mask = hidden.new_zeros(allowed.shape).masked_fill(
            ~allowed, torch.finfo(hidden.dtype).min
        )
        self_mask = self_mask[None, None]
    states = model.model.decoder(
        input_ids=prefixes.reshape(batch * groups, pack * length),
        attention_mask=self_mask,
        encoder_hidden_states=hidden,
        encoder_attention_mask=mask,
        use_cache=False,
        return_dict=True,
        **({"beam_pack": pack} if has_prompt else {}),
    ).last_hidden_state[:, length - 1 :: length]
    if model.model.config.tie_word_embeddings:
        states = states * model.model.model_dim**-0.5
    return model.model.lm_head(states).float().reshape(batch, width, -1)


@torch.inference_mode()
def decode(model, batch, trie, *, decoder, k=10, temperature=1.0, generator=None, normalized=False):
    """Beam optionally normalizes over eligible children. Samples always mask before the draw."""
    if temperature <= 0 or k <= 0 or decoder not in ("beam", "sample"):
        raise ValueError("Invalid decoder, k or temperature")
    encoded = model._history_encoder_outputs(batch)
    history = batch["history_item_ids"].masked_fill(~batch["history_mask"].bool(), 0)
    excluded = history.sort(1).values
    duplicate = torch.cat(
        (torch.zeros_like(excluded[:, :1], dtype=torch.bool), excluded[:, 1:] == excluded[:, :-1]),
        dim=1,
    )
    excluded = excluded.masked_fill(duplicate, 0)
    if (trie.leaf_items.numel() - excluded.ne(0).sum(1) < k).any():
        raise ValueError("Fewer eligible items than requested")
    device = history.device
    root = torch.full((len(history), 1, 1), model.decoder_start_token_id, device=device)
    root_logits = _logits(model, encoded, root) / temperature
    samples = []
    for _ in range(k if decoder == "sample" else 1):
        nodes = torch.zeros_like(root[:, :, 0])
        score = torch.zeros_like(nodes, dtype=torch.float)
        prefixes = root
        for depth, (child_table, token_table) in enumerate(zip(trie.children, trie.edge_tokens)):
            logits = root_logits if depth == 0 else _logits(model, encoded, prefixes) / temperature
            children, labels = child_table[nodes], token_table[nodes]
            eligible = trie.eligible(depth, children, excluded)
            if decoder == "sample":
                allowed = logits.gather(-1, labels).masked_fill(~eligible, -torch.inf)
                choice = torch.multinomial(allowed[:, 0].softmax(-1), 1, generator=generator)
                nodes = children[:, 0].gather(1, choice)
                token = labels[:, 0].gather(1, choice)
            else:
                if normalized:
                    allowed = logits.gather(-1, labels).masked_fill(~eligible, -torch.inf)
                    # An inactive beam can have no eligible children. Its entire row
                    # must remain -inf after log_softmax rather than propagating NaN.
                    logp = allowed.log_softmax(-1).masked_fill(~eligible, -torch.inf)
                else:
                    logp = (
                        logits.log_softmax(-1).gather(-1, labels).masked_fill(~eligible, -torch.inf)
                    )
                candidates = (score.unsqueeze(-1) + logp).flatten(1)
                score, choice = candidates.topk(min(k, candidates.shape[1]), dim=1)
                parent = choice // children.shape[-1]
                nodes = children.flatten(1).gather(1, choice).clamp_min(0)
                token = labels.flatten(1).gather(1, choice)
                prefixes = prefixes.gather(
                    1, parent.unsqueeze(-1).expand(-1, -1, prefixes.shape[-1])
                )
            prefixes = torch.cat((prefixes, token.unsqueeze(-1)), dim=-1)
        items = trie.leaf_items[nodes]
        if decoder == "beam":
            if not torch.isfinite(score).all():
                raise ValueError("Beam returned fewer than k valid unique items")
            return items, score
        samples.append(items)
        excluded = torch.cat((excluded, items), dim=1)
    return torch.cat(samples, dim=1), None


def pareto(points):
    """Maximal points, sorted by increasing NDCG."""
    front, max_y = [], -np.inf
    for x, y in sorted(set(map(tuple, points)), reverse=True):
        if not (np.isfinite(x) and np.isfinite(y) and x >= 0 and y >= 0):
            raise ValueError("Invalid objective")
        if y > max_y:
            front.append((x, y))
            max_y = y
    return front[::-1]


def hypervolume(points):
    prev, area = 0.0, 0.0
    for x, y in pareto(points):
        area += (x - prev) * y
        prev = x
    return float(area)


def _point_metrics(items, batch, novelty, tail, vectors):
    target = batch["target_item_ids"].reshape(-1).cpu()
    hit = items.eq(target[:, None])
    discount = 1 / torch.arange(2, 2 + items.shape[1], dtype=torch.float64).log2()
    vectors_k = vectors[items]
    # For unit vectors, ||sum v||² = k + 2 sum_{a<b} cos(a,b).
    k = items.shape[1]
    ild = 1 - (vectors_k.sum(1).square().sum(1) - k) / (k * (k - 1))
    per_rank = novelty[items]
    return {
        "target_item_id": target.numpy(),
        "ndcg": (hit * discount).sum(1).numpy(),
        "ndcg5": (hit[:, :5] * discount[:5]).sum(1).numpy(),
        "novelty": per_rank.mean(1).numpy(),
        "tail": tail[target].numpy(),
        "ild": ild.numpy(),
        "rank_novelty": per_rank.tolist(),
    }


def _write_json(path, payload):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


@contextmanager
def _parquet(path):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    stream = None

    def append(columns):
        nonlocal stream
        table = pa.table(columns)
        if stream is None:
            stream = pq.ParquetWriter(tmp, table.schema, compression="zstd")
        stream.write_table(table)

    try:
        yield append
        if stream is None:
            raise ValueError("Empty evaluation split")
        stream.close()
        os.replace(tmp, path)
    finally:
        if stream is not None:
            stream.close()
        tmp.unlink(missing_ok=True)


def _matches_identity(saved, expected):
    # Receipts written before the normalized-beam pilot used the full-vocabulary
    # beam policy. Their Sample runs already normalized over eligible children.
    legacy = dict(
        beam_normalization="full_vocabulary",
        token_normalization=(
            "eligible_children" if saved.get("decoder") == "sample" else "full_vocabulary"
        ),
    )
    return all(saved.get(key, legacy.get(key)) == value for key, value in expected.items())


class Evaluator:
    def __init__(
        self, inputs, model, loader, run, split, checkpoint, output_dir, seed, *, normalized=False
    ):
        self.model, self.loader = model, loader
        self.normalized = normalized
        self.device = next(model.parameters()).device
        self.inputs = inputs
        self.tokens = inputs.tokens.detach().cpu()
        self.trie = SIDTrie(self.tokens, self.device)
        self.novelty = inputs.novelty.detach().cpu().double()
        self.tail = inputs.tail.detach().cpu().bool()
        vectors = inputs.vectors.detach().cpu().float()
        norms = vectors[1:].norm(dim=1)
        if not ((norms > 0) & torch.isfinite(norms)).all():
            raise ValueError("Missing or non-finite RQ-VAE reconstruction")
        self.vectors = torch.nn.functional.normalize(vectors, dim=1)
        self.root = Path(output_dir) / run / split
        self.root.mkdir(parents=True, exist_ok=True)
        checkpoint = str(checkpoint)
        checkpoint_hash = sha256_file(checkpoint) if Path(checkpoint).is_file() else checkpoint
        input_id = getattr(inputs, "manifest_sha256", None)
        self.meta = dict(
            run=run,
            split=split,
            checkpoint=checkpoint_hash,
            seed=seed,
            input_manifest_sha256=input_id,
            history_policy="exclude_observed_history",
            beam_normalization="eligible_children" if normalized else "full_vocabulary",
            dataset_size=len(loader.dataset) if hasattr(loader, "dataset") else None,
            batch_size=getattr(loader, "batch_size", None),
        )
        self.seed = seed

    def batches(self, omega=None):
        for batch in self.loader:
            moved = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
            if omega is not None:
                moved["omega"] = torch.full(
                    (len(moved["user_ids"]),), float(omega), device=self.device
                )
            yield moved

    def users(self, batch):
        users = batch.get("raw_user_ids")
        if users is None:
            users = [self.inputs.dm.id2user[i] for i in batch["user_ids"].tolist()]
        return list(map(str, users))

    def point(self, decoder, *, temperature=None, omega=None, alpha=None, pool=None, metrics_only=False):
        if metrics_only and self.meta["split"] != "validation":
            raise ValueError("Metrics-only mode is limited to training validation")
        coords = dict(decoder=decoder, temperature=temperature, omega=omega, alpha=alpha)
        key = decoder + "".join(
            f"_{k}-{v:g}" for k, v in coords.items() if k != "decoder" and v is not None
        )
        directory = self.root / key
        directory.mkdir(exist_ok=True)
        receipt = directory / ("metrics.json" if metrics_only else "point.json")
        identity = dict(
            self.meta,
            **coords,
            token_normalization=(
                "eligible_children" if decoder == "sample" else self.meta["beam_normalization"]
            ),
        )
        if pool is not None:
            manifest = json.loads(Path(pool).with_suffix(".parquet.manifest.json").read_text())
            if not _matches_identity(manifest, self.pool_identity()):
                raise ValueError(f"Incompatible Beam-100 pool for {directory}")
        rec_path = directory / "recommendations.parquet"
        users_path = directory / "users.parquet"
        if receipt.is_file():
            recorded = json.loads(receipt.read_text())
            if not _matches_identity(recorded, identity):
                raise ValueError(f"Different evaluation already exists in {directory}")
            if not metrics_only and not (
                rec_path.is_file()
                and users_path.is_file()
                and rec_path.with_suffix(".parquet.manifest.json").is_file()
            ):
                raise ValueError(f"Incomplete evaluation {directory}")
            return recorded
        writer = None if metrics_only else TopKRecommendationWriter(
            output_path=rec_path,
            dataset="beauty",
            model_tag=f"{self.meta['run']}/{key}",
            item_semantic_ids=self.tokens,
            item_id_by_semantic_row=torch.arange(1, len(self.tokens) + 1),
            manifest=identity,
        )
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        start = time.monotonic()
        frames = []
        columns = ["user_id", "ndcg", "ndcg5", "tail", "ild", "novelty"]
        try:
            with (nullcontext() if metrics_only else _parquet(users_path)) as append:
                if pool is None:
                    batches = ((batch, None) for batch in self.batches(omega))
                else:
                    batches = self.reranked(pool, alpha)
                for batch, items in batches:
                    if items is None:
                        items, _ = decode(
                            self.model,
                            batch,
                            self.trie,
                            decoder=decoder,
                            k=10,
                            temperature=1 if temperature is None else temperature,
                            generator=generator,
                            normalized=self.normalized,
                        )
                    items = items.cpu()
                    users = self.users(batch)
                    metrics = dict(user_id=users, **_point_metrics(
                        items, batch, self.novelty, self.tail, self.vectors
                    ))
                    if writer is not None:
                        writer.observe(dict(batch, raw_user_ids=users), self.tokens[items - 1])
                        append(metrics)
                    else:
                        frames.append(pd.DataFrame({key: metrics[key] for key in columns}))
            if writer is not None:
                writer.finalize()
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
        df = pd.concat(frames, ignore_index=True) if metrics_only else pd.read_parquet(users_path, columns=columns)
        if df.user_id.duplicated().any():
            raise ValueError("LOO evaluation has duplicate users")
        tail = df.loc[df["tail"], "ndcg"]
        row = dict(
            identity,
            users=len(df),
            ndcg=df.ndcg.mean(),
            ndcg5=float(df.ndcg5.mean()),
            novelty=df.novelty.mean(),
            ild=float(df.ild.mean()),
            tail_ndcg=float(tail.mean()) if len(tail) else None,
            tail_users=len(tail),
            seconds=time.monotonic() - start,
            directory=str(directory),
        )
        _write_json(receipt, row)
        return row

    def pool_identity(self):
        return dict(
            self.meta,
            decoder="beam",
            width=100,
            temperature=1,
            omega=None,
            token_normalization=self.meta["beam_normalization"],
            log_probability=(
                "sum of eligible-child log_softmax at each SID token"
                if self.normalized
                else "sum of full-vocabulary log_softmax at each SID token"
            ),
        )

    def pool(self):
        path = self.root / "beam100.parquet"
        receipt = path.with_suffix(".parquet.manifest.json")
        identity = self.pool_identity()
        if receipt.is_file():
            previous = json.loads(receipt.read_text())
            if not path.is_file() or not _matches_identity(previous, identity):
                raise ValueError(f"Incompatible Beam-100 receipt {receipt}")
            return path
        start = time.monotonic()
        count = 0
        with _parquet(path) as append:
            for batch in self.batches():
                items, score = decode(
                    self.model, batch, self.trie, decoder="beam", k=100, normalized=self.normalized
                )
                users = self.users(batch)
                count += len(users)
                append(
                    dict(
                        user_id=users,
                        target_item_id=batch["target_item_ids"].tolist(),
                        history=batch["history_item_ids"]
                        .masked_fill(~batch["history_mask"].bool(), 0)
                        .tolist(),
                        item_ids=items.tolist(),
                        log_probabilities=score.tolist(),
                    )
                )
        _write_json(receipt, dict(identity, users=count, seconds=time.monotonic() - start))
        return path

    def reranked(self, pool, alpha):
        for block in pq.ParquetFile(pool).iter_batches(batch_size=128):
            df = block.to_pydict()
            items = torch.tensor(df["item_ids"], dtype=torch.long)
            score = (
                torch.tensor(df["log_probabilities"], dtype=torch.float64)
                + alpha * self.novelty[items].log()
            )
            top = score.argsort(dim=1, descending=True, stable=True)[:, :10]
            history = torch.tensor(df["history"], dtype=torch.long)
            batch = dict(
                raw_user_ids=df["user_id"],
                target_item_ids=torch.tensor(df["target_item_id"]),
                history_item_ids=history,
                history_mask=history.ne(0),
            )
            yield batch, items.gather(1, top)


@torch.inference_mode()
def evaluate_grid(
    inputs,
    model,
    loader,
    *,
    run,
    split,
    checkpoint,
    output_dir,
    omegas=OMEGAS,
    decoders=("beam", "sample"),
    seed=42,
    normalized=False,
):
    """One reproducible stream per point, using a fresh generator with the same seed."""
    evaluator = Evaluator(
        inputs, model, loader, run, split, checkpoint, output_dir, seed, normalized=normalized
    )
    was_training = model.training
    model.eval()
    try:
        return [evaluator.point(decoder, omega=omega) for omega in omegas for decoder in decoders]
    finally:
        model.train(was_training)


def verify_beam(evaluator, baseline, max_users=4):
    """Independent HF implementation versus the saved T=1 recommendations."""
    path = evaluator.root / "beam10_reproduction.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if (
            _matches_identity(
                saved,
                {
                    "checkpoint": baseline["checkpoint"],
                    "beam_normalization": evaluator.meta["beam_normalization"],
                },
            )
            and saved["mismatches"] == 0
        ):
            return
    first = next(iter(evaluator.batches()))
    batch = {
        k: v[:max_users] if torch.is_tensor(v) or isinstance(v, (list, tuple)) else v
        for k, v in first.items()
    }
    names = evaluator.users(batch)
    if evaluator.normalized:
        from flowrec.models.tiger import (
            TIGERSeenItemsLogitsProcessor,
            TIGERValidSequenceLogitsProcessor,
        )

        tiger = evaluator.model
        catalog = tiger.item_semantic_ids
        groups = tiger._get_step_token_to_items()
        input_ids, mask = tiger._encoder_inputs(batch, len(names))
        history = tiger._history_semantic_row_ids(batch, device=input_ids.device)
        if history is None:
            raise ValueError("Reference beam requires mapped history rows")
        processors = [
            TIGERValidSequenceLogitsProcessor(catalog, groups),
            TIGERSeenItemsLogitsProcessor(catalog, 10, history, groups),
        ]
        result = tiger.model.generate(
            input_ids=input_ids,
            attention_mask=mask,
            num_beams=10,
            num_return_sequences=10,
            max_new_tokens=catalog.size(1),
            logits_processor=processors,
            renormalize_logits=True,
            do_sample=False,
        )
        reference = result[:, 1:].reshape(len(names), 10, catalog.size(1)).cpu()
        description = "HF beam search with TIGER valid/seen processors and renormalize_logits=True"
    else:
        reference = evaluator.model.generate(
            batch, num_beams=10, num_return_sequences=10, exclude_seen_items=True
        ).cpu()
        description = "TigerModel.generate with beam=10 and history exclusion"
    recs = pd.read_parquet(
        Path(baseline["directory"]) / "recommendations.parquet",
        columns=["user_id", "rank", "item_id"],
        filters=[("user_id", "in", names)],
    )
    recs = recs.set_index(["user_id", "rank"]).reindex(
        pd.MultiIndex.from_product([names, range(1, 11)])
    )
    actual = evaluator.tokens[torch.tensor(recs.item_id.to_numpy().reshape(-1, 10)) - 1]
    mismatches = int(actual.ne(reference).any(-1).sum())
    _write_json(
        path,
        dict(
            checkpoint=baseline["checkpoint"],
            users=len(names),
            user_ids=names,
            ranks_per_user=10,
            mismatches=mismatches,
            reference=description,
            beam_normalization=evaluator.meta["beam_normalization"],
        ),
    )
    if mismatches:
        raise ValueError(f"{mismatches} reference Beam-10 ranks differ; inspect {path}")


@torch.inference_mode()
def evaluate_frozen(
    inputs,
    model,
    loader,
    *,
    split,
    checkpoint,
    output_dir,
    seed=42,
    temperatures=TEMPERATURES,
    alphas=ALPHAS,
    normalized=False,
):
    evaluator = Evaluator(
        inputs, model, loader, "frozen", split, checkpoint, output_dir, seed, normalized=normalized
    )
    was_training = model.training
    model.eval()
    try:
        baseline = evaluator.point("beam", temperature=1)
        verify_beam(evaluator, baseline)
        rows = [baseline]
        if alphas:
            pool = evaluator.pool()
            rows.extend(evaluator.point("rerank", alpha=a, pool=pool) for a in alphas)
        for temperature in temperatures:
            for decoder in ("beam", "sample"):
                if not (decoder == "beam" and temperature == 1):
                    rows.append(evaluator.point(decoder, temperature=temperature))
        return rows
    finally:
        model.train(was_training)


def _outside_metrics(directory, users, pool):
    """Per-user contribution outside frozen Beam-100, with full-list denominators."""
    missing = users.index.difference(pool.index)
    if len(missing):
        raise ValueError(f"{len(missing)} users missing from the frozen candidate pool")
    recs = pd.read_parquet(
        directory / "recommendations.parquet", columns=["user_id", "rank", "item_id", "in_history"]
    )
    if len(recs) != 10 * len(users) or recs.in_history.any():
        raise ValueError(f"Incomplete or ineligible top-10 in {directory}")
    matrix = (
        recs.pivot(index="user_id", columns="rank", values="item_id")
        .loc[users.index, range(1, 11)]
        .to_numpy()
    )
    if not np.isfinite(matrix).all() or (np.diff(np.sort(matrix, axis=1), axis=1) <= 0).any():
        raise ValueError(f"Missing or duplicate items in {directory}")
    candidates = np.stack(pool.loc[users.index, "item_ids"])
    outside = ~(matrix[:, :, None] == candidates[:, None, :]).any(axis=2)
    hit = matrix == users.target_item_id.to_numpy()[:, None]
    return np.column_stack(
        (
            outside.mean(1),
            (hit * outside / np.log2(np.arange(2, 12))).sum(1),
            (np.stack(users.rank_novelty) * outside).mean(1),
        )
    )


def _bootstrap_points(values, tail, draws, seed):
    """A single paired set of multinomial user resamples for all points and metrics."""
    n_users, n_points, n_metrics = values.shape
    rng = np.random.default_rng(seed)
    rep = np.empty((draws, n_points, n_metrics))
    flat = np.ascontiguousarray(values.reshape(n_users, -1))
    for start in range(0, draws, 16):
        size = min(16, draws - start)
        counts = np.stack(
            [
                np.bincount(rng.integers(n_users, size=n_users), minlength=n_users)
                for _ in range(size)
            ]
        ).astype(float)
        means = (counts @ flat).reshape(size, n_points, n_metrics) / n_users
        denominator = counts @ tail
        with np.errstate(divide="ignore", invalid="ignore"):
            means[:, :, 3] *= (n_users / denominator)[:, None]
        rep[start : start + size] = means
    return rep


def _difference(left_id, right_id, metric, delta, reps, split, draws, seed):
    finite = reps[np.isfinite(reps)]
    bounds = np.quantile(finite, [0.025, 0.975]) if len(finite) else [None, None]
    return dict(
        split=split,
        left=left_id,
        right=right_id,
        metric=metric,
        difference=delta,
        lower95=bounds[0],
        upper95=bounds[1],
        bootstrap_draws=draws,
        valid_draws=len(finite),
        bootstrap_seed=seed,
    )


def _front_extensions(rows, groups, boot, split, seed):
    """Distinguish a lower standalone HV from strict domination by the frozen grid."""
    b0b = groups.get(("frozen", "rerank"))
    if not b0b:
        return []
    points = np.array([(r["ndcg"], r["novelty"]) for r in rows])
    output = []
    for (run, decoder), ix in groups.items():
        if run == "frozen":
            continue
        baselines = {"B0b": b0b, "B0b_and_matching_B0a": b0b + groups.get(("frozen", decoder), [])}
        for name, anchor in baselines.items():
            baseline = points[anchor]
            xy = points[ix]
            is_new = ~(baseline[None, :, :] >= xy[:, None, :]).all(2).any(1)
            combined = ix + anchor
            base_hv = hypervolume(baseline)
            gain = hypervolume(points[combined]) - base_hv
            draws = np.array(
                [hypervolume(rep[combined, :2]) - hypervolume(rep[anchor, :2]) for rep in boot]
            )
            ci = np.quantile(draws, (0.025, 0.975))
            output.append(
                dict(
                    run=run,
                    decoder=decoder,
                    split=split,
                    baseline=name,
                    baseline_hv=base_hv,
                    standalone_hv=hypervolume(xy),
                    union_hv=base_hv + gain,
                    added_hv=gain,
                    lower95=ci[0],
                    upper95=ci[1],
                    points=len(ix),
                    points_beyond_baseline=int(is_new.sum()),
                    max_ndcg=xy[:, 0].max(),
                    baseline_max_ndcg=baseline[:, 0].max(),
                    max_novelty=xy[:, 1].max(),
                    baseline_max_novelty=baseline[:, 1].max(),
                    bootstrap_draws=len(boot),
                    bootstrap_seed=seed,
                )
            )
    return output


def write_report(rows, output_dir, *, pools=None, bootstrap_draws=1000, seed=42):
    """Aggregate explicit selected checkpoints. Users, targets and cohorts must align per split."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    records, summaries, fronts, comparisons, extensions = [], [], [], [], []
    pools = pools or {}
    for split in sorted({r["split"] for r in rows}):
        rows_split = [dict(r) for r in rows if r["split"] == split]
        pool = None
        pool_cost = 0.0
        if split in pools:
            pool_path = Path(pools[split])
            pool = pd.read_parquet(pool_path, columns=["user_id", "item_ids"]).set_index(
                "user_id", verify_integrity=True
            )
            pool_cost = json.loads(pool_path.with_suffix(".parquet.manifest.json").read_text())[
                "seconds"
            ]
        reference = None
        values = []
        groups = {}
        metric_names = ["ndcg", "novelty", "ild", "tail_ndcg"]
        if pool is not None:
            metric_names.extend(["outside_fraction", "outside_ndcg", "outside_novelty"])
        for i, row in enumerate(rows_split):
            directory = Path(row["directory"])
            users = (
                pd.read_parquet(directory / "users.parquet")
                .set_index("user_id", verify_integrity=True)
                .sort_index()
            )
            identity = users[["target_item_id", "tail"]]
            if reference is None:
                reference = identity
            elif not reference.equals(identity):
                raise ValueError(f"Different LOO users, targets or tail cohorts in {split}")
            group = (row["run"], row["decoder"])
            groups.setdefault(group, []).append(i)
            vals = users[["ndcg", "novelty", "ild"]].to_numpy(dtype=float)
            vals = np.column_stack((vals, users["tail"] * users.ndcg))
            if pool is not None:
                outside = _outside_metrics(directory, users, pool)
                row.update(zip(metric_names[4:], outside.mean(0)))
                vals = np.column_stack((vals, outside))
            values.append(vals)
            records.append(row)
        values = np.stack(values, axis=1)
        if bootstrap_draws < 1:
            raise ValueError("bootstrap_draws must be positive")
        boot = _bootstrap_points(values, reference["tail"].to_numpy(), bootstrap_draws, seed)
        extensions.extend(_front_extensions(rows_split, groups, boot, split, seed))
        group_hv = {}
        for (run, decoder), ix in groups.items():
            group_rows = [rows_split[i] for i in ix]
            if len({r["checkpoint"] for r in group_rows}) != 1:
                raise ValueError(
                    f"Multiple checkpoints in {run}/{decoder}/{split}; supply only the selected evaluation"
                )
            coords = [(r["ndcg"], r["novelty"]) for r in group_rows]
            front = pareto(coords)
            for point, r in zip(coords, group_rows):
                if point in front:
                    fronts.append(r)
            hv = hypervolume(coords)
            samples = np.array([hypervolume(rep[ix, :2]) for rep in boot])
            group_hv[run, decoder] = hv, samples
            tail_vals = [r["tail_ndcg"] for r in group_rows if r["tail_ndcg"] is not None]
            summaries.append(
                dict(
                    run=run,
                    decoder=decoder,
                    split=split,
                    points=len(ix),
                    users=len(reference),
                    hv=hv,
                    reference_x=0,
                    reference_y=0,
                    tail_ndcg_grid_mean=np.mean(tail_vals) if tail_vals else None,
                    ild_grid_mean=np.mean([r["ild"] for r in group_rows]),
                    seconds=sum(r["seconds"] for r in group_rows)
                    + (pool_cost if decoder == "rerank" else 0),
                )
            )
        group_keys = list(groups)
        for ii, left in enumerate(group_keys):
            for right in group_keys[:ii]:
                # Compare each decoder to its own grid and the shared deterministic B0b baseline.
                if left[1] != right[1] and "rerank" not in (left[1], right[1]):
                    continue
                lh, ls = group_hv[left]
                rh, rs = group_hv[right]
                left_omega = {rows_split[i]["omega"] for i in groups[left]}
                right_omega = {rows_split[i]["omega"] for i in groups[right]}
                # A fixed-omega control is compared at its matched point below.
                if None in left_omega or None in right_omega or left_omega == right_omega:
                    comparisons.append(
                        _difference(
                            "/".join(left),
                            "/".join(right),
                            "hv",
                            lh - rh,
                            ls - rs,
                            split,
                            bootstrap_draws,
                            seed,
                        )
                    )
                if None not in left_omega and len(left_omega) > 1 and left_omega == right_omega:
                    for m, name in enumerate(metric_names):
                        ix, jx = groups[left], groups[right]
                        observed_left = [rows_split[i].get(name) for i in ix]
                        observed_right = [rows_split[j].get(name) for j in jx]
                        if None in observed_left or None in observed_right:
                            continue
                        delta = np.mean(observed_left) - np.mean(observed_right)
                        sampled = boot[:, ix, m].mean(1) - boot[:, jx, m].mean(1)
                        comparisons.append(
                            _difference(
                                "/".join(left),
                                "/".join(right),
                                f"{name}_grid_mean",
                                delta,
                                sampled,
                                split,
                                bootstrap_draws,
                                seed,
                            )
                        )
                for i in groups[left]:
                    for j in groups[right]:
                        l, r = rows_split[i], rows_split[j]
                        if (
                            l["omega"] is not None
                            and r["omega"] is not None
                            and l["omega"] != r["omega"]
                        ):
                            continue
                        for m, name in enumerate(metric_names):
                            if l.get(name) is None or r.get(name) is None:
                                continue
                            lid = f"{l['run']}/{Path(l['directory']).name}"
                            rid = f"{r['run']}/{Path(r['directory']).name}"
                            comparisons.append(
                                _difference(
                                    lid,
                                    rid,
                                    name,
                                    l[name] - r[name],
                                    boot[:, i, m] - boot[:, j, m],
                                    split,
                                    bootstrap_draws,
                                    seed,
                                )
                            )
    for name, data in [
        ("points", records),
        ("fronts", fronts),
        ("summary", summaries),
        ("paired_bootstrap", comparisons),
    ]:
        pd.DataFrame(data).to_csv(root / f"{name}.csv", index=False)
    if extensions:
        pd.DataFrame(extensions).to_csv(root / "front_extension.csv", index=False)
    return summaries
