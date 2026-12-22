"""Summarize selected Amazon benchmark results and paired uncertainty from per-user outputs."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

from .inputs import DEFAULT_ROOT, sha256_file
from .latency import report_latency, validate_measurement, timing_path, serving_grids

SEEDS = (42, 43, 44)
CELLS = [(d, b) for d in ("beauty", "instruments") for b in ("tiger", "gpt2")]
OMEGAS = (0., .2, .4, .6, .8, 1.)
STANDARD = tuple(sorted(1 - a / 8 for a in (0, .25, .5, 1, 2, 4, 8)))
GRIDS = {"matched_6": OMEGAS, "standard_7": STANDARD}
FIXED = {"F_w0": 0., "F_w05": .5, "F_w1": 1.}
M1, M2, M3A, M3B, M4 = "M1_vargrad_self", "M2_vargrad_sastilt", "M3a_grpo", "M3b_soft_grpo", "M4_snis_ce"
SFT, BEAM, SAS, EXACT = "SFT_frozen", "B0b_v005", "B0b_sastilt", "B0_exact_v005"
CONTROLS = (SFT, BEAM, SAS, EXACT, "B0b_raw", "B0_exact_raw")
METHODS = (M1, M2, M3A, M3B, M4)
BASE = ["dataset", "backbone", "method", "split", "decoder", "seed"]
METRICS = ["ndcg", "novelty", "ild"]
RUN_METRICS = ["HV_00", "HV_norm", "mean_ild", "mean_coverage", "mean_tail_ndcg", "mean_outside_beam100_share",
               "novelty_span", "spearman", "grid_seconds", "serving_grid_seconds"]
LEVELS = (.4, .5, .6)
LEVEL_METRICS = [f"ndcg_at_{n:.2f}" for n in LEVELS]


def read(path):
    return json.loads(path.read_text())


def hv(points, nadir=0.):
    """Dominated 2D hypervolume of one or more sets of [NDCG, novelty] pairs."""
    x = points[..., 0]
    order = np.argsort(x, axis=-1)
    x = np.take_along_axis(x, order, axis=-1)
    y = np.take_along_axis(points[..., 1], order, axis=-1)
    heights = np.maximum.accumulate(np.maximum(y - nadir, 0.)[..., ::-1], axis=-1)[..., ::-1]
    return (np.diff(x, axis=-1, prepend=0.) * heights).sum(axis=-1)


def matched(points, level):
    # Sort by descending novelty, then descending NDCG. Only strict NDCG improvements survive.
    order = np.lexsort((-points[:, 0], -points[:, 1]))
    front = []
    for x, y in points[order]:
        if not front or (y < front[-1][1] and x > front[-1][0]):
            front.append((x, y))
    xs, ys = np.asarray(front)[::-1].T
    return np.interp(level, ys, xs, left=np.nan, right=np.nan)


def bootstrap_weights(n, draws, seed):
    rng = np.random.default_rng(seed)
    weights = np.empty((draws, n), dtype=np.float64)
    for i in range(draws):
        weights[i] = np.bincount(rng.integers(n, size=n), minlength=n)
    return weights / n


@dataclass
class Point:
    row: dict
    boot: np.ndarray | None


def collect_cell(root, dataset, backbone, draws, bootstrap_seed):
    cell = root / dataset / backbone
    controls = list((cell / "controls").glob("*/*/*/point.json"))
    trained = list((cell / "runs").glob("*/seed-*/selected/*/*/*/point.json"))
    if not (controls or trained):
        return []
    receipt = root / "inputs" / dataset / "manifest.json"
    manifest, digest = read(receipt), sha256_file(receipt)
    catalog = manifest["catalog_items"]
    prior_users, prior_targets, pools, pool_seconds = {}, {}, {}, {}
    points, seen = [], set()
    weights = None
    for path in sorted(controls + trained):
        p = read(path)
        method, split, decoder, w = p["run"], p["split"], p["decoder"], p["omega"]
        if ((p["dataset"], p["backbone"], p["input_manifest_sha256"]) != (dataset, backbone, digest)
            or not p["normalized"] or split not in ("validation", "test") or decoder not in ("beam", "sample")
            or path.parents[2].name != method or path.parents[1].name != split):
            raise ValueError(f"Unexpected point identity at {path}")
        seed, completed = None, False
        if path.is_relative_to(cell / "runs"):
            run = path.parents[4]
            seed = int(run.name.removeprefix("seed-"))
            if seed not in SEEDS or run.parent.name != method or method not in (*METHODS, *FIXED, "soup"):
                raise ValueError(f"Unknown training run at {path}")
            c = read(run / "config.json")
            if (c["seed"], c["dataset"], c["backbone"], c["method"], c["input_manifest_sha256"], c["eval_seed"]) != (
                    seed, dataset, backbone, method, digest, p["seed"]):
                raise ValueError(f"Training seed or input mismatch at {path}")
            completed = (run / "complete.json").is_file()
            if method == "soup":
                endpoints = [read(cell / "runs" / m / run.name / "complete.json")["checkpoint_sha256"]
                             for m in ("F_w0", "F_w1")]
                expected = hashlib.sha256(json.dumps([*endpoints, w]).encode()).hexdigest()
            else:
                expected = read(run / "selection.json")["checkpoint_sha256"]
            if expected != p["checkpoint"]:
                raise ValueError(f"Selected checkpoint mismatch at {path}")
        else:
            if method not in CONTROLS or p["checkpoint"] != digest or p["seed"] != 42:
                raise ValueError(f"Invalid control provenance at {path}")
            marker = "exact-complete.json" if method.startswith("B0_exact") else "beam-complete.json"
            completed = (cell / "controls" / marker).is_file()
        key = (method, seed, split, decoder, w)
        if key in seen:
            raise ValueError(f"Duplicate point {key}")
        seen.add(key)
        n = manifest["splits"][split]["examples"]
        directory = path.parent
        dataset_file = directory / "users.parquet"
        frame = pd.read_parquet(dataset_file, columns=["user_id", "target_item_id", "item_ids", "tail", *METRICS])
        frame["user_id"] = frame.user_id.astype(str)
        frame = frame.set_index("user_id", verify_integrity=True).sort_index()
        targets = frame.target_item_id.to_numpy()
        if (len(frame) != n or p["users"] != n or
            not frame.index.equals(prior_users.setdefault(split, frame.index)) or
            not np.array_equal(targets, prior_targets.setdefault(split, targets))):
            raise ValueError(f"Unpaired held-out users/targets at {path}")
        recs = directory / "recommendations.parquet"
        if pq.ParquetFile(recs).metadata.num_rows != n * 10 or not recs.with_suffix(".parquet.manifest.json").exists():
            raise ValueError(f"Incomplete recommendation export at {path}")
        ids = np.stack(frame.item_ids).astype(np.int32)
        values = frame[METRICS].to_numpy(dtype=float)
        if (ids.shape != (n, 10) or (ids < 1).any() or (ids > catalog).any()
                or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any() or not np.isfinite(values).all()):
            raise ValueError(f"Malformed user recommendations at {path}")
        observed = dict(zip(METRICS, values.mean(axis=0)))
        observed.update(coverage=np.unique(ids).size / catalog, tail_ndcg=frame.loc[frame["tail"], "ndcg"].mean())
        if not all(np.isclose(v, p[k], atol=1e-8, rtol=0) for k, v in observed.items()):
            raise ValueError(f"Aggregate/user disagreement at {path}")
        if split not in pools:
            base = cell / "controls" / SFT / split / "beam100.parquet"
            pool = None
            if base.is_file() and base.with_suffix(".json").is_file():
                receipt_pool = read(base.with_suffix(".json"))
                if (receipt_pool["users"], receipt_pool["input_sha256"], receipt_pool["width"]) != (n, digest, 100):
                    raise ValueError(f"Unexpected pool provenance at {base}")
                pool_seconds[split] = receipt_pool.get("seconds", np.nan)
                src = pd.read_parquet(base, columns=["user_id", "item_ids"])
                src["user_id"] = src.user_id.astype(str)
                src = src.set_index("user_id", verify_integrity=True).sort_index()
                pool = np.stack(src.item_ids).astype(np.int32)
                if pool.shape != (n, 100) or not frame.index.equals(src.index):
                    raise ValueError(f"Wrong Beam-100 user cohort at {base}")
            pools[split] = pool
        pool = pools[split]
        outside = np.nan if pool is None else 1 - np.mean((ids[:, :, None] == pool[:, None, :]).any(axis=2))
        if split == "test" and weights is None:
            weights = bootstrap_weights(n, draws, bootstrap_seed)
        boot = weights @ values if split == "test" else None
        row = dict(zip(BASE, (dataset, backbone, method, split, decoder, seed)))
        concurrent = method.startswith("B0")
        row.update(omega=w, eval_seed=p["seed"], users=n, complete_run=completed, checkpoint=p["checkpoint"],
                   reference_sha256=digest, nadir_ok=observed["novelty"] > .25, outside_beam100_share=outside,
                   recording_seconds=p["seconds"], point_wall_seconds=np.nan if concurrent else p["seconds"],
                   amortized_seconds_per_user=np.nan if concurrent else p["seconds"] / n,
                   single_query_seconds=np.nan,
                   shared_beam100_control_pass_seconds=pool_seconds.get(split, np.nan) if method.startswith("B0b") else np.nan,
                   **observed)
        row.update(report_latency(cell, method, seed, split, decoder, w, p["checkpoint"], digest))
        points.append(Point(row, boot))
    return points


def aggregate(points, frozen, *, grid, preference_count):
    ordered = sorted(points, key=lambda p: p.row["omega"] if p.row["omega"] is not None else -1)
    r = ordered[0].row
    scores = np.asarray([[p.row[k] for k in METRICS] for p in ordered])
    all_ok = all(p.row["nadir_ok"] for p in ordered)
    w = np.array([p.row["omega"] for p in ordered], dtype=float)
    row = {k: r[k] for k in BASE}
    boot = np.stack([p.boot for p in ordered], axis=1) if r["split"] == "test" else None
    row.update(grid=grid, points=len(ordered), expected_points=preference_count, nadir_ok=all_ok,
               complete_run=all(p.row["complete_run"] for p in ordered), users=r["users"])
    values = {}
    if len(ordered) != preference_count:
        return row, values
    row["HV_00"] = hv(scores)
    if boot is not None:
        values["HV_00"] = hv(boot)
    if all_ok and frozen and frozen.row["ndcg"] > 0:
        row["HV_norm"] = hv(scores, .25) / (.75 * frozen.row["ndcg"])
        if boot is not None and (frozen.boot[:, 0] > 0).all():
            values["HV_norm"] = hv(boot, .25) / (.75 * frozen.boot[:, 0])
    row.update(mean_ild=scores[:, 2].mean(), mean_coverage=np.mean([p.row["coverage"] for p in ordered]),
               mean_tail_ndcg=np.mean([p.row["tail_ndcg"] for p in ordered]),
               mean_outside_beam100_share=np.mean([p.row["outside_beam100_share"] for p in ordered]),
               grid_seconds=np.sum([p.row["point_wall_seconds"] for p in ordered]),
               serving_grid_seconds=r.get(f"serving_grid_seconds_{grid}", np.nan))
    if np.isfinite(w).all() and len(w) > 1:
        row["novelty_span"] = scores[0, 1] - scores[-1, 1]
        row["spearman"] = stats.spearmanr(1 - w, scores[:, 1]).statistic if np.ptp(scores[:, 1]) else np.nan
    if boot is not None:
        values["mean_ild"] = boot[:, :, 2].mean(axis=1)
    for level, metric in zip(LEVELS, LEVEL_METRICS):
        row[metric] = matched(scores[:, :2], level)
        if boot is not None and np.isfinite(row[metric]):
            values[metric] = np.array([matched(rep[:, :2], level) for rep in boot])
    return row, values


def group_runs(points):
    groups, frozen = {}, {}
    for p in points:
        r = p.row
        key = tuple(r[k] for k in BASE)
        groups.setdefault(key, []).append(p)
        if r["method"] == SFT:
            frozen[(r["split"], r["decoder"])] = p
    runs = []
    for (_, _, name, split, decoder, _), group in groups.items():
        grids = {"matched_6": OMEGAS}
        if name == "B0b_raw":
            grids = GRIDS
        elif name == SFT:
            grids = {"singleton": (None,)}
        elif name in FIXED:
            grids = {"fixed": (FIXED[name],)}
        by_w = {None if p.row["omega"] is None else round(p.row["omega"], 8): p for p in group}
        for grid, levels in grids.items():
            selected = [by_w[round(x, 8) if x is not None else None] for x in levels
                        if (round(x, 8) if x is not None else None) in by_w]
            if selected:
                runs.append(aggregate(selected, frozen.get((split, decoder)), grid=grid, preference_count=len(levels)))
    return runs


def inference(pairs, *, deterministic=False):
    """Three predeclared seeds, paired user-index resamples shared across all seeds."""
    out = {}
    for seed, (delta, reps) in pairs.items():
        tag = "control" if seed is None else str(seed)
        out["delta_" + tag] = delta
        if np.isfinite(reps).all():
            out["user_variance_" + tag] = np.var(reps, ddof=1)
    if not deterministic and set(pairs) != set(SEEDS):
        return dict(out, status="incomplete_seeds", available_pairs=len(pairs))
    if not pairs:
        return dict(out, status="unavailable", available_pairs=0)
    deltas = np.array([v[0] for v in pairs.values()])
    reps = np.stack([v[1] for v in pairs.values()])
    estimate = deltas.mean()
    out.update(available_pairs=len(pairs), mean_delta=estimate)
    if not deterministic:
        out.update(sd_delta=deltas.std(ddof=1), positive_seeds=int((deltas > 0).sum()))
    if not np.isfinite(reps).all():
        return dict(out, status="bootstrap_out_of_support")
    lo, hi = np.quantile(reps.mean(axis=0), [.025, .975])
    out.update(user_ci_low=lo, user_ci_high=hi, mean_user_variance=np.var(reps, axis=1, ddof=1).mean())
    if deterministic:
        return dict(out, status="deterministic_control")
    between = out["sd_delta"] ** 2
    total = out["mean_user_variance"] + (4 / 3) * between
    df = 2 * (1 + out["mean_user_variance"] / (4 / 3 * between)) ** 2 if between > 0 else np.inf
    critical = stats.t.ppf(.975, df)
    se = np.sqrt(total)
    p = float(2 * stats.t.sf(abs(estimate) / se, df)) if se else float(estimate == 0)
    return dict(out, status="complete", seed_variance=between, total_variance=total, df=df,
                ci_low=estimate - critical * se, ci_high=estimate + critical * se, p_raw=p)


def holm(rows):
    # Retain unmeasured preregistered tests in the denominator, conservatively assigning p=1.
    hypotheses = sorted([r for r in rows if r["family"] == "secondary"], key=lambda r: r.get("p_raw", 1.))
    high = 0.
    for i, row in enumerate(hypotheses):
        row["holm_family_size"] = len(hypotheses)
        if "p_raw" in row:
            high = max(high, (len(hypotheses) - i) * row["p_raw"])
            row["p_holm"] = min(1., high)


def contrast_rows(dataset, backbone, runs):
    table = {(r["method"], r["decoder"], r["seed"]): (r, b) for r, b in runs
             if r["split"] == "test" and r["grid"] in ("matched_6", "singleton")
             and r["points"] == r["expected_points"] and r["complete_run"]}
    out = []
    def compare(family, left, right, decoder, metrics):
        deterministic = left in CONTROLS and right in CONTROLS
        for metric in metrics:
            paired = {}
            for seed in ((None,) if deterministic else SEEDS):
                a = table.get((left, decoder, None if left in CONTROLS else seed))
                b = table.get((right, decoder, None if right in CONTROLS else seed))
                if a and b and metric in a[1] and metric in b[1]:
                    paired[seed] = a[0][metric] - b[0][metric], a[1][metric] - b[1][metric]
            out.append(dict(dataset=dataset, backbone=backbone, split="test", grid="matched_6",
                            decoder=decoder, family=family, left=left, right=right, metric=metric,
                            **inference(paired, deterministic=deterministic)))
    hv_metrics = ["HV_00", "HV_norm"]
    for left, right in ((M1, BEAM), (M2, BEAM), (M2, SAS)):
        compare("co_primary", left, right, "beam", hv_metrics)
        compare("exploratory", left, right, "beam", LEVEL_METRICS)
    for right in (M3A, M3B, M4, EXACT):
        compare("secondary", M1, right, "beam", [*hv_metrics, "mean_ild"])
        if right != EXACT:
            compare("secondary", M1, right, "sample", [*hv_metrics, "mean_ild"])
        compare("exploratory", M1, right, "beam", LEVEL_METRICS)
    for method in METHODS:
        compare("secondary", method, SFT, "sample", [*hv_metrics, "mean_ild"])
    for left, right in ((EXACT, BEAM), ("B0_exact_raw", "B0b_raw")):
        compare("oracle_pruning", left, right, "beam", [*hv_metrics, *LEVEL_METRICS])
    return out


def fixed_comparisons(points):
    lookup = {(p.row["method"], p.row["decoder"], p.row["seed"], p.row["omega"]): p for p in points
              if p.row["split"] == "test" and p.row["complete_run"]}
    result = []
    for right, levels in [*((m, [w]) for m, w in FIXED.items()), ("soup", OMEGAS)]:
        for decoder in ("beam", "sample"):
            for w in levels:
                for i, metric in enumerate(METRICS):
                    pairs = {}
                    for seed in SEEDS:
                        left_p = lookup.get((M1, decoder, seed, w))
                        right_p = lookup.get((right, decoder, seed, w))
                        if left_p and right_p:
                            pairs[seed] = left_p.row[metric] - right_p.row[metric], left_p.boot[:, i] - right_p.boot[:, i]
                    result.append(dict(dataset="beauty", backbone="tiger", split="test", decoder=decoder,
                                       omega=w, left=M1, right=right, metric=metric, **inference(pairs)))
    return result


def summarize(rows, keys, metrics):
    if not rows:
        return []
    result = []
    for identity, group in pd.DataFrame(rows).groupby(keys, dropna=False, sort=False):
        first = group.iloc[0]
        control = first["method"] in CONTROLS
        valid = group[group["complete_run"]]
        for metric in metrics:
            g = valid.dropna(subset=[metric]) if metric in valid else valid.iloc[:0]
            vals = g[metric].to_numpy() if len(g) else np.array([])
            seeds = sorted(int(s) for s in g.seed.dropna())
            full = seeds == list(SEEDS)
            stats_row = dict(zip(keys, identity), metric=metric, available_seeds=len(seeds),
                             seeds=",".join(map(str, seeds)), status="incomplete_seeds")
            if control and len(vals) == 1:
                stats_row.update(mean=float(vals[0]), status="deterministic_control")
            elif full:
                stats_row.update(mean=vals.mean(), sd=vals.std(ddof=1), status="complete")
            result.append(stats_row)
    return result


def plots(out, points):
    measured = [p for p in points if p["split"] == "test" and p["decoder"] == "beam" and p["complete_run"]]
    if not measured:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = pd.DataFrame(measured)
    colors = {name: plt.get_cmap("tab10")(i % 10) for i, name in enumerate(
        (SFT, BEAM, SAS, EXACT, M1, M2, M3A, M3B, M4, "soup"))}
    def curves(dataset, backbone, method, field):
        subset = data[(data.dataset == dataset) & (data.backbone == backbone) & (data.method == method)]
        if method == SFT:
            if len(subset):
                yield "frozen", np.array([np.nan]), np.array([subset.iloc[0][field]]), None
            return
        subset = subset[subset.omega.isin(OMEGAS)]
        if method in CONTROLS:
            if len(subset) == len(OMEGAS):
                yield "frozen", np.array(OMEGAS), subset.set_index("omega").loc[list(OMEGAS), field].to_numpy(), None
            return
        matrix = subset.pivot(index="omega", columns="seed", values=field).reindex(OMEGAS).dropna(axis=1)
        if set(matrix.columns) == set(SEEDS):
            yield "3 seeds", np.array(OMEGAS), matrix.mean(axis=1).to_numpy(), matrix.std(axis=1, ddof=1).to_numpy()
        else:
            for seed in matrix:
                yield f"seed {int(seed)}", np.array(OMEGAS), matrix[seed].to_numpy(), None

    emitted = []
    def save(fig, axes, name, title):
        handles = {}
        for ax in np.ravel(axes):
            h, labels = ax.get_legend_handles_labels()
            handles.update(zip(labels, h))
            ax.grid(alpha=.2)
        if handles:
            fig.suptitle(title, y=.99)
            fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, fontsize=8)
            fig.tight_layout(rect=(0, .13, 1, .95))
            fig.savefig(out / name, dpi=145)
            emitted.append(name)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for (d, b), ax in zip(CELLS, axes.flat):
        ax.set(title=f"{d.title()} · {b.upper()}", xlabel="Novelty@10", ylabel="NDCG@10")
        for method in colors:
            for (tag, _, x, _), (_, _, y, sd) in zip(curves(d, b, method, "novelty"), curves(d, b, method, "ndcg")):
                order = np.lexsort((-y, -x))
                keep = []
                for i in order:
                    if not keep or (x[i] < x[keep[-1]] and y[i] > y[keep[-1]]):
                        keep.append(i)
                ax.plot(x[keep], y[keep], ".-", color=colors[method], label=f"{method} ({tag})")
                if sd is not None:
                    ax.fill_between(x[keep], (y - sd)[keep], (y + sd)[keep], color=colors[method], alpha=.12)
    save(fig, axes, "pareto.png", "Test Beam-10 Pareto fronts")

    fig, axes = plt.subplots(3, 4, figsize=(16, 10), squeeze=False)
    for col, (d, b) in enumerate(CELLS):
        for row, metric in enumerate(("ild", "coverage", "outside_beam100_share")):
            ax = axes[row, col]
            ax.set(title=f"{d.title()} · {b.upper()}" if row == 0 else None,
                   xlabel="Preference ω", ylabel=metric)
            for method in (BEAM, EXACT, *METHODS):
                for tag, w, y, sd in curves(d, b, method, metric):
                    if not np.isfinite(y).all():
                        continue
                    ax.plot(w, y, ".-", color=colors[method], label=f"{method} ({tag})")
                    if sd is not None:
                        ax.fill_between(w, y - sd, y + sd, color=colors[method], alpha=.12)
    save(fig, axes, "diversity.png", "Test Beam-10 diversity and exposure")

    fig, axes = plt.subplots(2, 4, figsize=(16, 7), squeeze=False)
    for col, (d, b) in enumerate(CELLS):
        for row, metric in enumerate(("ndcg", "novelty")):
            ax = axes[row, col]
            ax.set(title=f"{d.title()} · {b.upper()}" if row == 0 else None, xlabel="Preference ω", ylabel=f"Δ {metric}")
            exact = list(curves(d, b, EXACT, metric))
            if not exact:
                continue
            _, w, oracle, _ = exact[0]
            for method, direction, label in ((BEAM, -1, "Exact − Beam-100"), (M1, 1, "M1 − Exact")):
                for tag, _, y, sd in curves(d, b, method, metric):
                    delta = direction * (y - oracle)
                    ax.plot(w, delta, ".-", color=colors[method], label=f"{label} ({tag})")
                    if sd is not None:
                        ax.fill_between(w, delta - sd, delta + sd, color=colors[method], alpha=.12)
            ax.axhline(0, color="grey", lw=.6)
    save(fig, axes, "oracle.png", "Test exact-catalog pruning and amortization gaps")
    return emitted


def latency_rows(root):
    """Include completed timing measurements even while a full-cohort evaluation is pending."""
    rows = []
    for dataset, backbone in CELLS:
        cell = root / dataset / backbone
        for path in sorted((cell / "latency").glob("*/*/*/*.json")):
            record = read(path)
            validate_measurement(record)
            ident = record["identity"]
            method, seed, split, decoder = [ident[k] for k in ("method", "seed", "split", "decoder")]
            digest = sha256_file(root / "inputs" / dataset / "manifest.json")
            if (timing_path(cell, method, seed, split, decoder) != path or
                    (ident["dataset"], ident["backbone"], ident["input_manifest_sha256"]) != (dataset, backbone, digest)
                    or read(cell.parent / "latency_device.json")["uuid"] != ident["gpu"]["uuid"]):
                raise ValueError(f"Latency receipt has incompatible source or device: {path}")
            if method in CONTROLS:
                valid = all(d == digest for d in ident["checkpoints"].values())
            elif method == "soup":
                ends = read(cell / "runs" / method / f"seed-{seed}" / "complete.json")["endpoint_sha256"]
                # Endpoint integer notation is part of the production soup checkpoint identity.
                valid = all(ident["checkpoints"][f"{w:g}"] ==
                            hashlib.sha256(json.dumps([*ends, w]).encode()).hexdigest() for w in (0,.2,.4,.6,.8,1))
            else:
                selected = read(cell / "runs" / method / f"seed-{seed}" / "complete.json")["checkpoint_sha256"]
                valid = set(ident["checkpoints"].values()) == {selected}
            if not valid:
                raise ValueError(f"Timed checkpoint differs from the selected snapshot: {path}")
            origin = dict(dataset=dataset, backbone=backbone, method=method, seed=seed, split=split, decoder=decoder,
                          gpu_uuid=ident["gpu"]["uuid"], device_name=ident["gpu"]["name"], rounds=ident["rounds"],
                          queries=len(ident["queries"]), input_manifest_sha256=digest, receipt=str(path.relative_to(root)))
            for category, names in (("single_seconds", ident["checkpoints"]), ("grid_seconds", serving_grids(method))):
                for name in names:
                    sample = [row[category][name] for row in record["samples"]]
                    rows.append(dict(**origin, timing=("single" if category == "single_seconds" else "grid"),
                                     preference_or_grid=name, median_seconds=np.median(sample),
                                     mean_seconds=np.mean(sample), p95_seconds=np.percentile(sample,95)))
    return rows


def cell_status(root, dataset, backbone):
    cell = root / dataset / backbone
    preflight = "pending"
    for filename, state in (("preflight_probe.json", "probe only"), ("preflight_failed.json", "failed"),
                            ("preflight.json", "passed")):
        if (cell / filename).is_file():
            preflight = ("failed" if state == "passed" and read(cell / filename).get("passed") is not True else state)
    gate = read(cell / "stage0.json") if (cell / "stage0.json").is_file() else {}
    runs = list((cell / "runs").glob("*/seed-*/complete.json"))
    return dict(dataset=dataset, backbone=backbone, preflight=preflight,
                stage0="passed" if gate.get("passed") else ("failed" if gate else "pending"),
                completed_training=sum(p.parents[1].name != "soup" for p in runs),
                expected_training=24 if (dataset, backbone) == ("beauty", "tiger") else 15,
                monotone=gate.get("monotone"), span=gate.get("span"), baseline_span=gate.get("baseline_span"),
                span_ratio=gate.get("span_ratio"), delta_08_minus_10=gate.get("delta_08_minus_10"),
                beam_controls=(cell / "controls/beam-complete.json").is_file(),
                exact_controls=(cell / "controls/exact-complete.json").is_file())


def csv(path, rows, columns):
    frame = pd.DataFrame(rows)
    for k in columns:
        if k not in frame:
            frame[k] = np.nan
    frame = frame[[*columns, *(k for k in frame if k not in columns)]]
    frame.to_csv(path, index=False)


def generate(root=DEFAULT_ROOT, out=None, *, draws=1000, bootstrap_seed=42):
    root = Path(root).resolve()
    out = Path(out or root / "report").resolve()
    if draws < 2:
        raise ValueError("At least two bootstrap draws required")
    if not root.is_dir():
        raise FileNotFoundError(root)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Report destination already contains files. Select a fresh --out: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    point_rows, run_rows, contrasts, fixed, states = [], [], [], [], []
    for dataset, backbone in CELLS:
        points = collect_cell(root, dataset, backbone, draws, bootstrap_seed)
        runs = group_runs(points)
        point_rows.extend(p.row for p in points)
        run_rows.extend(r for r, _ in runs)
        contrasts += contrast_rows(dataset, backbone, runs)
        if (dataset, backbone) == ("beauty", "tiger"):
            fixed = fixed_comparisons(points)
        states.append(cell_status(root, dataset, backbone))
    latency = latency_rows(root)
    holm(contrasts)
    run_keys = ["dataset", "backbone", "method", "split", "decoder", "grid"]
    summary = [dict(unit="grid", **r) for r in summarize(run_rows, run_keys, RUN_METRICS + LEVEL_METRICS)]
    summary += [dict(unit="point", **r) for r in summarize(point_rows, [*run_keys[:-1], "omega"],
                [*METRICS, "tail_ndcg", "coverage", "outside_beam100_share", "single_query_seconds"])]
    matched_rows = [{**{k: r[k] for k in BASE + ["grid", "complete_run"]}, "target_novelty": lv,
                     "ndcg": r.get(m), "support": np.isfinite(r.get(m, np.nan))}
                    for r in run_rows if r["points"] == r["expected_points"] for lv, m in zip(LEVELS, LEVEL_METRICS)]
    stats_cols = ["available_pairs", "status", *(f"delta_{s}" for s in SEEDS), "positive_seeds", "mean_delta",
                  "sd_delta", "mean_user_variance", "seed_variance", "total_variance", "user_ci_low",
                  "user_ci_high", "ci_low", "ci_high", "p_raw"]
    with TemporaryDirectory(dir=out.parent, prefix=".mor-report-") as tmp:
        dest = Path(tmp) / "report"
        dest.mkdir()
        csv(dest / "per_seed_points.csv", point_rows, BASE + ["omega", *METRICS, "tail_ndcg", "coverage",
            "outside_beam100_share", "single_query_seconds", "recording_seconds", "point_wall_seconds",
            "amortized_seconds_per_user", "complete_run"])
        csv(dest / "per_seed_metrics.csv", run_rows, BASE + ["grid", *RUN_METRICS, "nadir_ok"])
        csv(dest / "multi_seed_summary.csv", summary, ["unit", *run_keys, "omega", "metric", "available_seeds",
                                                       "status", "mean", "sd"])
        csv(dest / "matched_novelty_ndcg.csv", matched_rows, BASE + ["grid", "target_novelty", "ndcg", "support"])
        csv(dest / "contrasts_holm_rubin.csv", contrasts, ["dataset", "backbone", "split", "decoder", "grid",
            "family", "left", "right", "metric", *stats_cols, "p_holm", "holm_family_size"])
        csv(dest / "amortization_vs_fixed_and_soup.csv", fixed, ["dataset", "backbone", "split", "decoder",
            "left", "right", "omega", "metric", *stats_cols])
        csv(dest / "appendix_standard_7.csv", [r for r in run_rows if r["grid"] == "standard_7"],
            BASE + ["grid", *RUN_METRICS])
        csv(dest / "serving_latency.csv", latency, ["dataset", "backbone", "method", "seed", "split", "decoder",
            "timing", "preference_or_grid", "queries", "rounds", "median_seconds", "mean_seconds", "p95_seconds", "gpu_uuid", "receipt"])
        csv(dest / "cell_status.csv", states, list(states[0]))
        figs = plots(dest, point_rows)
        completed = sum(s["completed_training"] for s in states)
        primary = [r for r in contrasts if r["family"] == "co_primary" and r["status"] == "complete"]
        lines = ["# Amazon RT-MOGFN benchmark", "",
                 f"{completed} of 69 training runs have completion receipts. The report includes "
                 f"{len(point_rows)} measured operating points and {len(primary)} of 24 complete co-primary contrasts.", "",
                 "| Dataset | Backbone | Preflight | Stage 0 | Completed training | Monotone | Novelty span / baseline span | Δ Nov(0.8, 1.0) |",
                 "|---|---|---|---|---:|---|---:|---:|"]
        def f(value):
            return "—" if value is None or pd.isna(value) else f"{value:.5g}"
        for state in states:
            s = state
            lines.append(f"| {s['dataset']} | {s['backbone']} | {s['preflight']} | {s['stage0']} | "
                         f"{s['completed_training']} / {s['expected_training']} | {s['monotone'] if s['monotone'] is not None else '—'} | "
                         f"{f(s['span'])} / {f(s['baseline_span'])} | {f(s['delta_08_minus_10'])} |")
        if primary:
            lines += ["", "## Co-primary test comparisons", "",
                      "| Dataset | Backbone | Contrast | Metric | Δ42 | Δ43 | Δ44 | Mean ± SD | Rubin 95% interval |",
                      "|---|---|---|---|---:|---:|---:|---:|---:|"]
            for r in primary:
                lines.append(f"| {r['dataset']} | {r['backbone']} | {r['left']} − {r['right']} | {r['metric']} | "
                    f"{f(r['delta_42'])} | {f(r['delta_43'])} | {f(r['delta_44'])} | {f(r['mean_delta'])} ± "
                    f"{f(r['sd_delta'])} | [{f(r['ci_low'])}, {f(r['ci_high'])}] |")
        elif point_rows:
            lines += ["", "Three paired training seeds and complete comparator grids are required for co-primary inference."]
        else:
            lines += ["", "No selected validation or test points have been published. The CSVs record the planned comparisons and their availability."]
        nadir_fail = sum(not r["nadir_ok"] for r in point_rows)
        lines += ["", "## Metrics and inference", "",
            f"Of {len(point_rows)} operating points, {nadir_fail} have mean novelty at or below 0.25. "
            "HV_norm uses the frozen NDCG for the same split, cell and decoder, and rescales novelty by 0.75. "
            "Missing reference measurements or a failed nadir check leave HV_norm blank. "
            "Matched-novelty interpolation is restricted to the observed nondominated front.",
            "", f"The {draws:,} paired bootstrap draws resample the same ordered user IDs across methods, seeds and the frozen denominator "
            f"(RNG seed {bootstrap_seed}). ILD contrasts average over the six preferences. The user-only interval takes percentiles of the paired "
            "seed-mean bootstrap deltas. Rubin intervals use mean within-seed bootstrap variance plus 4/3 times the sample variance of the "
            "three observed seed deltas and Rubin’s degrees of freedom. Secondary tests share one Holm family across cells, metrics and decoders. "
            "Pending tests retain their place in that family. Co-primary and exploratory p-values are unadjusted.",
            "", "Frozen-control comparisons have a user-only interval. Only three complete trained seeds receive a mean, SD and Rubin interval. "
            "A bootstrap interpolant outside either front’s support leaves its inferential interval blank. The archive uses evaluation RNG seed 42 "
            "for all trained seeds. The seed column identifies training initialization. Empty seed cells identify frozen controls.",
            "", f"The independent latency benchmark supplies {len(latency)} point/grid summaries. It measures six held-out histories "
            "spanning the observed history-length distribution, one history per request. The timed interval runs from a GPU-resident "
            "batch to CPU top-10 IDs after warmup. Single-query and serving-grid columns give the median of actual synchronized requests. "
            "Frozen reranking and exhaustive grids reuse the candidate pool or catalog scores within a query. Soup weights are preloaded. "
            "Dataset-level GPU UUIDs bind hardware across methods. ",
            "", "Wall-clock columns distinguish complete-point recording time, amortized seconds per user and independently measured single-query latency. "
            "A trained grid reports the sum of serial point durations. Shared Beam-100 and exhaustive-oracle recording windows overlap, so their "
            "per-method elapsed grid time is unavailable. The shared Beam-100 control-pass duration is recorded separately when available. The Beam-100 pool enables matched-user outside-pool shares.",
            "", "## Data and outputs", "",
            "All official users and observed-history exclusions are retained. Instruments contains 7,555 repeated training gold targets, "
            "1,263 repeated validation targets and 833 repeated test targets. Ineligible training gold receives a uniform eligible draw. "
            "Repeated held-out targets contribute zero hit and NDCG.",
            "", "[Operating points](per_seed_points.csv) · [Per-seed grids](per_seed_metrics.csv) · [Across-seed summaries](multi_seed_summary.csv) · "
            "[Matched novelty](matched_novelty_ndcg.csv) · [Contrasts](contrasts_holm_rubin.csv) · "
            "[Fixed preferences and weight soups](amortization_vs_fixed_and_soup.csv) · [Standard-seven appendix](appendix_standard_7.csv) · "
            "[Cell status](cell_status.csv) · [Measured serving latency](serving_latency.csv)"]
        for fig in figs:
            lines += ["", f"![{fig.split('.')[0].title()}]({fig})"]
        if figs:
            lines += ["", "Shaded ribbons show ±1 across-seed sample SD where all three checkpoints are present."]
        (dest / "REPORT.md").write_text("\n".join(lines) + "\n")
        dest.replace(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    p = parser.parse_args()
    print(generate(p.root, p.out))
