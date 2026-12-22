"""Collect frozen controls and selected conditional checkpoints after transfer."""

import json
import pandas as pd
from pathlib import Path

from scripts.beauty_conditional.evaluate import write_report


def _plot_fronts(fronts, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for split, points in fronts.groupby("split"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
        for ax, sampled, title in zip(
            axes, (False, True), ("Beam-10 and Beam-100 rerank", "Sample-10")
        ):
            subset = points.loc[
                (points.decoder.eq("sample") == sampled) | points.decoder.eq("rerank")
            ]
            if points.run.str.startswith("M_").any():
                subset = subset.loc[subset.run.str.startswith("M_") | subset.run.eq("frozen")]
            for (run, decoder), rows in subset.groupby(["run", "decoder"]):
                rows = rows.sort_values("ndcg")
                label = f"{run} {decoder}" if run == "frozen" else run
                ax.plot(
                    rows.ndcg,
                    rows.novelty,
                    marker="o",
                    markersize=4,
                    linestyle="--" if decoder == "rerank" else "-",
                    label=label,
                )
            ax.set(title=title, xlabel="NDCG@10", ylabel="Mean novelty@10")
            ax.grid(alpha=0.2)
            if not subset.empty:
                ax.legend(fontsize=8)
        fig.suptitle(f"Beauty 2014 LOO · {split}")
        fig.savefig(directory / f"fronts_{split}.png", dpi=160)
        plt.close(fig)


def _plot_omega(points, directory):
    import matplotlib.pyplot as plt

    stage1 = points.loc[points.run.isin(["F1", "F2", "F3"])]
    for split, rows in stage1.groupby("split"):
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True, sharex=True)
        for column, decoder in enumerate(("beam", "sample")):
            for run, data in rows.loc[rows.decoder.eq(decoder)].groupby("run"):
                data = data.sort_values("omega")
                for ax, metric in zip(axes[:, column], ("ndcg", "novelty")):
                    ax.plot(data.omega, data[metric], marker="o", label=run)
            axes[0, column].set(
                title="Beam-10" if decoder == "beam" else "Sample-10", ylabel="NDCG@10"
            )
            axes[1, column].set(xlabel="ω, relevance weight", ylabel="Mean novelty@10")
        for ax in axes.flat:
            ax.grid(alpha=0.2)
            ax.legend()
        fig.suptitle(f"Known-Flow DB · {split}")
        fig.savefig(directory / f"stage1_omega_{split}.png", dpi=160)
        plt.close(fig)


def _m4_contrasts(contrasts):
    """Orient selected paired differences as conditional M4 minus the comparator."""
    rows = []
    for row in contrasts.to_dict("records"):
        left = row["left"]
        right = row["right"]
        if not (left.startswith("M_vargrad/") or right.startswith("M_vargrad/")):
            continue
        if not left.startswith("M_vargrad/"):
            left, right = right, left
            row["difference"] = -row["difference"]
            row["lower95"], row["upper95"] = -row["upper95"], -row["lower95"]
        comparator = right.split("/")[0]
        if comparator in ("F1", "F2", "F3"):
            continue
        matched_fixed = comparator.startswith("vargrad_") and "_omega-" in left
        front = row["metric"] == "hv" and comparator in (
            "frozen",
            "M_prefix_ce",
            "M_item_ce",
            "M_grpo",
            "M_db",
        )
        same_grid = row["metric"].endswith("_grid_mean")
        if matched_fixed or front or same_grid:
            rows.append(dict(row, left=left, right=right))
    return pd.DataFrame(rows)


def write_selected_report(root, *, bootstrap_draws=1000, seed=42):
    """Rebase receipts after a transfer and include only each run's selected model."""
    root = Path(root)
    rows, pools, benchmarks = [], {}, {}

    def add(directory, expected_sha=None, training_seed=None, checkpoint_step=None):
        for path in sorted(directory.glob("*/point.json")):
            row = json.loads(path.read_text())
            if expected_sha is not None and row["checkpoint"] != expected_sha:
                raise ValueError(f"{path} belongs to a different checkpoint")
            rows.append(
                dict(
                    row,
                    directory=str(path.parent),
                    evaluation_seed=row["seed"],
                    training_seed=training_seed,
                    checkpoint_step=checkpoint_step,
                )
            )

    for split in ("validation", "test"):
        frozen = root / "frozen" / split
        add(frozen)
        if (frozen / "beam100.parquet.manifest.json").exists():
            pools[split] = frozen / "beam100.parquet"
    for receipt in sorted((root / "training").glob("*/result.json")):
        result = json.loads(receipt.read_text())
        run = receipt.parent.name
        step = result["best_step"]
        checkpoint = result["checkpoint_sha256"]
        benchmarks[run] = result["benchmark"]
        add(receipt.parent / f"step-{step}" / run / "validation", checkpoint, result["seed"], step)
        add(root / "test" / run / "test", checkpoint, result["seed"], step)
    if not rows:
        raise ValueError("No frozen controls or selected-model evaluations")
    summaries = write_report(
        rows, root / "report", pools=pools, bootstrap_draws=bootstrap_draws, seed=seed
    )
    for row in summaries:
        timing = benchmarks.get(row["run"])
        if timing:
            row.update(timing)
            row["fit_seconds"] = sum(
                timing[k]
                for k in (
                    "training_seconds",
                    "calibration_seconds",
                    "reward_preparation_seconds",
                    "trie_seconds",
                )
            )
            row["fit_and_validation_seconds"] = row["fit_seconds"] + timing["evaluation_seconds"]
    pd.DataFrame(summaries).to_csv(root / "report" / "summary.csv", index=False)
    dest = root / "report"
    _plot_fronts(pd.read_csv(dest / "fronts.csv"), dest)
    frame = pd.read_csv(dest / "points.csv")
    _plot_omega(frame, dest)
    if "outside_ndcg" in frame:
        frame["outside_ndcg_share"] = frame.outside_ndcg / frame.ndcg.where(frame.ndcg > 0)
        frame["outside_novelty_share"] = frame.outside_novelty / frame.novelty.where(
            frame.novelty > 0
        )
        frame.to_csv(dest / "points.csv", index=False)
    if frame.run.eq("M_vargrad").any():
        _m4_contrasts(pd.read_csv(dest / "paired_bootstrap.csv")).to_csv(
            dest / "m4_comparisons.csv", index=False
        )
    return summaries


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Aggregate completed frozen and selected-model evaluations"
    )
    parser.add_argument("--report-root", required=True, type=Path)
    parser.add_argument("--bootstrap-draws", default=1000, type=int)
    args = parser.parse_args()
    write_selected_report(args.report_root, bootstrap_draws=args.bootstrap_draws)
