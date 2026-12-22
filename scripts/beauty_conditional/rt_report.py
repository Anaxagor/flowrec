"""Audit selected reward-tilted runs against the original Beauty LOO pilot."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import (
    ALPHAS, OMEGAS, _bootstrap_points, _difference, hypervolume, write_report,
)

ORIGINAL = ("M_vargrad", "M_grpo")
RT = ("rt_vargrad", "rt_grpo")
SPLITS = ("validation", "test")


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def collect(directory, run, split, checkpoint, manifest, *, seed=None, step=None):
    rows = []
    expected = ({("rerank", a) for a in ALPHAS} if run == "frozen" else
                {(decoder, w) for decoder in ("beam", "sample") for w in OMEGAS})
    paths = directory.glob("rerank_alpha-*/point.json" if run == "frozen" else "*/point.json")
    for path in sorted(paths):
        row = read(path)
        key = (row["decoder"], row["alpha"] if run == "frozen" else row["omega"])
        check(key in expected, f"Unexpected or duplicate grid point {path}")
        expected.remove(key)
        check((row["run"], row["split"], row["checkpoint"]) == (run, split, checkpoint),
              f"Wrong run, split or selected checkpoint at {path}")
        check(row["input_manifest_sha256"] == manifest and row["history_policy"] == "exclude_observed_history",
              f"Input provenance mismatch at {path}")
        recs = path.parent / "recommendations.parquet"
        metadata = read(recs.with_suffix(".parquet.manifest.json"))
        for field in ("run", "split", "checkpoint", "omega", "decoder", "seed", "batch_size",
                      "history_policy", "input_manifest_sha256"):
            check(metadata[field] == row[field], f"{field} in top-k receipt differs at {path}")
        check(metadata["top_k"] == 10 and metadata["num_rows"] == pq.ParquetFile(recs).metadata.num_rows
              == row["users"] * 10 and row["users"] == row["dataset_size"] == metadata["num_users"] == 22363,
              f"Incomplete top-k at {path}")
        cols = ["user_id", "target_item_id", "ndcg", "novelty", "tail", "ild"]
        users = pd.read_parquet(path.parent / "users.parquet", columns=cols)
        tail = users.loc[users["tail"], "ndcg"]
        check(len(users) == users.user_id.nunique() == row["users"] and len(tail) == row["tail_users"],
              f"Incomplete per-user outcomes at {path}")
        values = users[["ndcg", "novelty", "ild"]]
        np.testing.assert_allclose([*values.mean().values, tail.mean()],
                                   [row[x] for x in ("ndcg", "novelty", "ild", "tail_ndcg")],
                                   rtol=2e-6, atol=1e-8, err_msg=str(path))
        rows.append(dict(row, directory=str(path.parent), training_seed=seed, checkpoint_step=step))
    check(not expected, f"Missing {sorted(expected)} under {directory}")
    return rows


def selection_audit(directory, run, chosen, config):
    """Rebuild the selection decision when receipts for every validation survived transfer."""
    total = config.get("train_steps", config.get("steps"))
    interval = config.get("validation_interval", config.get("validate_every"))
    opportunities = list(range(interval, total + 1, interval))
    results = []
    for step in opportunities:
        paths = (directory / f"step-{step}" / run / "validation").glob("beam_omega-*/point.json")
        points = [read(p) for p in paths]
        if len(points) != len(OMEGAS):
            continue
        check(all((r["split"], r["run"], r["decoder"]) == ("validation", run, "beam") for r in points)
              and {r["omega"] for r in points} == set(OMEGAS), f"Invalid validation grid at {run}/{step}")
        results.append((step, hypervolume([(r["ndcg"], r["novelty"]) for r in points]),
                        np.mean([r["tail_ndcg"] for r in points])))
    if len(results) == len(opportunities):
        best_hv = max(r[1] for r in results)
        eligible = [r for r in results if r[1] >= best_hv - config.get("hv_tolerance", 1e-4)]
        check(max(eligible, key=lambda r: (r[2], r[1], -r[0]))[0] == chosen,
              f"Selected step disagrees with validation in {directory}")
    return dict(train_steps=total, train_batch=config["batch_size"],
                scheduled_validations=len(opportunities), audited_validations=len(results))


def collect_selected(root, runs, manifest):
    rows, timings = [], []
    for run in runs:
        directory = root / "training" / run
        result = read(directory / "result.json")
        step, digest = result["best_step"], result["checkpoint_sha256"]
        check(sha256_file(directory / "best.pt") == digest, f"Wrong best.pt for {run}")
        selected = collect(directory / f"step-{step}" / run / "validation", run, "validation", digest,
                           manifest, seed=result["seed"], step=step)
        receipt_grid = {(r["decoder"], r["omega"]): r for r in result["best_validation"]}
        check(len(receipt_grid) == len(selected), f"Incomplete best_validation in {directory}")
        for row in selected:
            ref = receipt_grid[row["decoder"], row["omega"]]
            check(ref["checkpoint"] == digest and all(ref[k] == row[k] for k in ("ndcg", "novelty", "ild")),
                  f"Selected metrics disagree in {directory}")
        rows.extend(selected)
        rows.extend(collect(root / "test" / run / "test", run, "test", digest, manifest,
                            seed=result["seed"], step=step))
        beam = [r for r in selected if r["decoder"] == "beam"]
        if "beam_hv" in result:
            np.testing.assert_allclose(hypervolume([(r["ndcg"], r["novelty"]) for r in beam]),
                                       result["beam_hv"], rtol=1e-10)
        protocol = selection_audit(directory, run, step, read(directory / "config.json"))
        timing = result["benchmark"]
        timings.append(dict(**protocol, run=run, best_step=step, checkpoint_sha256=digest, training_seed=result["seed"],
                            **timing))
    return rows, timings


def endpoint_report(rows, draws, seed):
    records = []
    frame = pd.DataFrame([r for r in rows if r["omega"] in (0, 1)])
    for (run, split, decoder), pair in frame.groupby(["run", "split", "decoder"]):
        zero, one = pair.sort_values("omega").to_dict("records")
        def outcomes(row):
            metrics = ["ndcg", "novelty", "ild"]
            return pd.read_parquet(Path(row["directory"]) / "users.parquet",
                                   columns=["user_id", *metrics]).set_index("user_id").sort_index()
        lo, hi = outcomes(zero), outcomes(one)
        check(lo.index.equals(hi.index), "Unpaired endpoint users")
        delta = (hi - lo).to_numpy(dtype=float)
        # Reuse the common user bootstrap. Position 3 of its API is the tail-NDCG channel.
        values = np.column_stack((delta, np.zeros(len(delta))))[:, None, :]
        replicates = _bootstrap_points(values, np.ones(len(delta)), draws, seed)[:, 0]
        for j, metric in enumerate(lo.columns):
            records.append(dict(run=run, decoder=decoder, omega0=zero[metric], omega1=one[metric],
                **_difference(f"{run}/omega-1", f"{run}/omega-0", metric, delta[:, j].mean(),
                              replicates[:, j], split, draws, seed)))
    return pd.DataFrame(records)


def contrasts_with_b0b(rows, draws, seed):
    """Mean ILD across each predeclared grid, paired over users despite unequal grid lengths."""
    groups = {}
    for row in rows:
        key = (row["split"], row["run"], row["decoder"])
        users = pd.read_parquet(Path(row["directory"]) / "users.parquet", columns=["user_id", "ild"])
        groups.setdefault(key, []).append(users.set_index("user_id").ild)
    contrasts = []
    for (split, run, decoder), data in groups.items():
        if run not in RT:
            continue
        def grid_mean(points):
            return pd.concat(points, axis=1).sort_index().mean(axis=1)
        delta = (grid_mean(data) - grid_mean(groups[split, "frozen", "rerank"])).to_numpy()
        values = np.column_stack((delta, np.zeros((len(delta), 3))))[:, None, :]
        replicates = _bootstrap_points(values, np.ones(len(delta)), draws, seed)[:, 0, 0]
        contrasts.append(_difference(f"{run}/{decoder}", "frozen/rerank", "ild_grid_mean",
                                     delta.mean(), replicates, split, draws, seed))
    return contrasts


def experiment_report(output, points, timings, comparisons, audit):
    summary = pd.read_csv(output / "summary.csv")
    outcomes = pd.DataFrame(points)
    labels = {"frozen": "Frozen B0b", "M_vargrad": "Original VarGrad-TB (M4)", "M_grpo": "Original GRPO",
              "rt_vargrad": "RT-VarGrad", "rt_grpo": "RT-GRPO"}
    beam = summary.loc[summary.decoder.isin(["beam", "rerank"])].set_index(["run", "split"])
    best = beam.xs("test", level="split").hv.idxmax()
    lines = ["# Reward-tilted conditional TIGER on Beauty 2014 LOO", "",
             f"{labels[best]} achieved the largest test Beam-grid hypervolume "
             f"({beam.loc[(best, 'test'), 'hv']:.6f}). Each split contains 22,363 users. "
             "The comparisons use the same users, target items, history exclusions, novelty, RQ-VAE "
             "vectors and B1+B2 tail cohort on each split.", "",
             "## Beam-10 results", "",
             "Hypervolume uses NDCG@10 and Novelty@10 with reference (0, 0). ILD is the mean "
             "pairwise cosine distance in the top ten, averaged equally over the six conditional "
             "points or the seven B0b reranking coefficients.", "",
             "| Method | Validation HV | Test HV | Validation ILD | Test ILD |",
             "|---|---:|---:|---:|---:|"]
    for run, label in labels.items():
        v, t = (beam.loc[(run, split)] for split in SPLITS)
        lines.append(f"| {label} | {v.hv:.6f} | {t.hv:.6f} | "
                     f"{v.ild_grid_mean:.5f} | {t.ild_grid_mean:.5f} |")
    sample = summary.loc[summary.decoder.eq("sample") & summary.split.eq("test")].set_index("run")
    lines += ["", f"With Sample-10 on test, RT-VarGrad and RT-GRPO reached HV "
              f"{sample.loc['rt_vargrad', 'hv']:.6f} and {sample.loc['rt_grpo', 'hv']:.6f}. "
              f"Their respective ILDs were {sample.loc['rt_vargrad', 'ild_grid_mean']:.5f} and "
              f"{sample.loc['rt_grpo', 'ild_grid_mean']:.5f}."]
    extension = pd.read_csv(output / "front_extension.csv")
    extension = extension.loc[extension.baseline.eq("B0b") & extension.split.eq("test") &
                              extension.decoder.eq("beam")].set_index("run")
    lines += ["", "The combined-front comparison asks how much each model adds to the seven "
              "frozen B0b points. It retains all nondominated points from both grids.", "",
              "| Model added to test B0b | Beam points beyond B0b | Δ union HV [95% CI] |",
              "|---|---:|---:|"]
    for run in RT:
        r = extension.loc[run]
        lines.append(f"| {labels[run]} | {int(r.points_beyond_baseline)} / {int(r.points)} | "
                     f"{r.added_hv:+.6f} [{r.lower95:+.6f}, {r.upper95:+.6f}] |")
    lines += ["", "## Endpoints", "",
              "Each cell lists NDCG@10 / Novelty@10. The novelty and relevance endpoints are "
              "ω=0 and ω=1 for the conditional models. For frozen B0b they are α=8 and α=0. "
              "All values in this table use Beam decoding.", "",
              "| Method | Validation, novelty | Validation, relevance | Test, novelty | Test, relevance |",
              "|---|---:|---:|---:|---:|"]
    for run, label in labels.items():
        values = []
        subset = outcomes.loc[outcomes.run.eq(run) & outcomes.decoder.isin(["beam", "rerank"])]
        column, ends = ("alpha", (8, 0)) if run == "frozen" else ("omega", (0, 1))
        for split in SPLITS:
            for endpoint in ends:
                row = subset.loc[subset.split.eq(split) & subset[column].eq(endpoint)].iloc[0]
                values.append(f"{row.ndcg:.5f} / {row.novelty:.5f}")
        lines.append("| " + " | ".join([label, *values]) + " |")
    effects = pd.read_csv(output / "omega_endpoints.csv")
    effects = effects.loc[effects.split.eq("test") & effects.decoder.eq("beam")].set_index(["run", "metric"])
    lines.append("")
    for run in RT:
        changes = []
        for metric, label in [("ndcg", "NDCG"), ("novelty", "novelty")]:
            row = effects.loc[(run, metric)]
            changes.append(f"{label} by {row.difference:+.5f} [{row.lower95:+.5f}, {row.upper95:+.5f}]")
        lines.append(f"For {labels[run]}, moving from ω=0 to ω=1 on test changed " + " and ".join(changes) + ".")
    lines += ["", "## Paired test differences", "",
              f"Each bootstrap replicate resamples users jointly across all grid points and methods. "
              f"The brackets give the 95% percentile interval from {audit['bootstrap_draws']:,} replicates "
              f"with seed {audit['bootstrap_seed']}. These intervals describe user-level variation "
              "for the selected checkpoints. The training comparison has one seed per method.", "",
              "| Beam comparison, first method minus second | Δ HV [95% CI] | Δ ILD [95% CI] |",
              "|---|---:|---:|"]
    for left, right in [("rt_vargrad", "frozen"), ("rt_grpo", "frozen"),
                        ("rt_vargrad", "M_vargrad"), ("rt_grpo", "M_grpo"), ("rt_grpo", "rt_vargrad")]:
        values = []
        lhs, rhs = left + "/beam", right + ("/rerank" if right == "frozen" else "/beam")
        pair = comparisons.loc[comparisons.left.eq(lhs) & comparisons.right.eq(rhs) & comparisons.split.eq("test")]
        for metric in ("hv", "ild_grid_mean"):
            row = pair.loc[pair.metric.eq(metric)].iloc[0]
            values.append(f"{row.difference:+.6f} [{row.lower95:+.6f}, {row.upper95:+.6f}]")
        lines.append("| " + " | ".join([f"{labels[left]} − {labels[right]}", *values]) + " |")
    lines += ["", "## Training and checkpoint selection", "",
              "All four trained models used batch size 32. Checkpoint selection used validation "
              "Beam HV and then mean validation Tail NDCG@10 within 0.0001 of the maximum HV. "
              "The RT runs used 8,000 updates and the original runs used 1,024. Differences from "
              "the original methods include the longer training budget.", "",
              "| Model | Seed | Updates | Selected update | Validation grids audited | ms/update | Training s | Validation s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in timings.itertuples():
        lines.append(f"| {labels[row.run]} | {row.training_seed} | {row.train_steps:,} | "
                     f"{row.best_step:,} | {row.audited_validations}/{row.scheduled_validations} | "
                     f"{row.optimizer_step_seconds * 1000:.1f} | {row.training_seconds:.1f} | "
                     f"{row.evaluation_seconds:.1f} |")
    if "offline_shortlist_cpu_seconds" in timings.columns:
        cost = timings.loc[timings.run.eq("rt_vargrad"), "offline_shortlist_cpu_seconds"].iloc[0]
        if pd.notna(cost):
            lines += ["", f"The shared offline SASRec shortlist took {cost:.1f} CPU seconds. "
                      "RT-VarGrad uses its maximum-relevance candidate in the proposal."]
    lines += ["", "## Supporting results", "",
              "The CSVs preserve separate Beam and Sample fronts, user-paired intervals, "
              "the contribution of items outside frozen Beam-100 and endpoint changes. "
              "[Grid metrics](summary.csv) · [Paired grid comparisons](grid_comparisons.csv) · "
              "[Endpoint intervals](omega_endpoints.csv) · [Union with B0b](front_extension.csv) · "
              "[Per-point metrics](points.csv) · [Measured times](training_timing.csv) · "
              "[Audit](audit.json)", ""]
    (output / "experiment-report.md").write_text("\n".join(lines))


def main(root, baseline, draws=1000, seed=42):
    if (baseline / "vast-results").is_dir():
        baseline = baseline / "vast-results"
    root, baseline = root.resolve(), baseline.resolve()
    check(root != baseline, "RT and baseline outputs must be distinct")
    manifest = sha256_file(baseline / "manifest.json")
    inputs = read(baseline / "manifest.json")
    new_manifest = sha256_file(root / "manifest.json") if (root / "manifest.json").is_file() else manifest
    if new_manifest != manifest:
        relocated = read(root / "manifest.json")
        for key in ("input_sha256", "output_sha256", "splits", "ordered_id2user_sha256",
                    "ordered_id2item_sha256", "eligibility", "tail_cohorts"):
            check(inputs[key] == relocated[key], f"Non-equivalent input manifest: {key}")
    rows, pools = [], {}
    for split in SPLITS:
        directory = baseline / "frozen" / split
        rows.extend(collect(directory, "frozen", split, inputs["input_sha256"]["tiger_checkpoint"], manifest))
        pools[split] = directory / "beam100.parquet"
    old, old_times = collect_selected(baseline, ORIGINAL, manifest)
    new, new_times = collect_selected(root, RT, new_manifest)
    rows.extend(old + new)
    for r in rows:
        check(r["tail_users"] == inputs["tail_cohorts"][r["split"]], "Different target cohort")
    output = root / "report"
    write_report(rows, output, pools=pools, bootstrap_draws=draws, seed=seed)
    # This report includes B0b only. Drop the redundant composite emitted when B0a is absent.
    extension = pd.read_csv(output / "front_extension.csv")
    extension.loc[extension.baseline.eq("B0b")].to_csv(output / "front_extension.csv", index=False)
    endpoint_report(rows, draws, seed).to_csv(output / "omega_endpoints.csv", index=False)
    paired = pd.read_csv(output / "paired_bootstrap.csv")
    paired = paired.loc[paired.left.str.startswith("rt_") & paired.metric.isin(["hv", "ild_grid_mean"])]
    paired = pd.concat([paired, pd.DataFrame(contrasts_with_b0b(rows, draws, seed))], ignore_index=True)
    paired.to_csv(output / "grid_comparisons.csv", index=False)
    timings = pd.DataFrame(old_times + new_times)
    timings.to_csv(output / "training_timing.csv", index=False)
    audit = dict(points=len(rows), users_per_split=22363, baseline_manifest=manifest, rt_manifest=new_manifest,
                 topk_rows_checked=sum(r["users"] * 10 for r in rows), bootstrap_draws=draws,
                 bootstrap_seed=seed, evaluation_seeds=sorted({r["seed"] for r in rows}),
                 evaluation_batch_sizes=sorted({r["batch_size"] for r in rows}))
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    experiment_report(output, rows, timings, paired, audit)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", default=1000, type=int)
    args = parser.parse_args()
    print(main(args.root, args.baseline, args.bootstrap_draws))
