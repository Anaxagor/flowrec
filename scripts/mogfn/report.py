"""Audit frozen test points. Read recommendation dumps once, never rerun the model."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from flowrec.evaluation.mogfn_metrics import CatalogMetrics
from flowrec.evaluation.pareto import hypervolume
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.pareto_test import TestMetrics, require
from scripts.mor_amazon.inputs import load_inputs

GRID = [0., .25, .5, .75, 1.]
KEY = ["method", "variant", "reward", "tau", "sampler", "num_beams", "accuracy_floor"]


def summarize(points):
    fronts = []
    for key, frame in points.groupby(KEY + ["seed"], dropna=False):
        frame = frame.sort_values("weight")
        fixed = key[1] == "fixed"
        single = len(frame) == 1 and frame.weight.isna().all()
        if not single and frame.weight.tolist() != GRID:
            raise ValueError(f"Incomplete or duplicate preference grid for {key}")
        if frame.run.nunique() != (5 if fixed else 1) or frame.checkpoint_sha256.nunique() != (5 if fixed else 1):
            raise ValueError(f"Inconsistent checkpoints for {key}")
        record = dict(zip(KEY + ["seed"], key))
        record.update(hv=hypervolume(zip(frame.ndcg10, frame.novelty10)),
                      runs=frame.run.nunique(), training_epochs=int(frame.drop_duplicates("run").epochs.sum()))
        for metric in ("ndcg10", "novelty10", "coverage10", "sasrec10"):
            if not single and metric in frame:
                record["delta_"+metric] = frame[metric].iloc[-1] - frame[metric].iloc[0]
        fronts.append(record)
    return pd.DataFrame(fronts)


@torch.inference_mode()
def report(args):
    inputs = load_inputs("beauty", "tiger", args.root)
    dataset = args.root / "inputs/beauty"
    test = sha256_file(dataset / "test.parquet")
    metrics = TestMetrics(dataset)
    loader = inputs.dm.test_dataloader()
    catalog = CatalogMetrics(inputs, DataLoader(loader.dataset, batch_size=256, shuffle=False,
                             num_workers=0, collate_fn=loader.collate_fn), metrics.users, args.device)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    sources, rows = {}, []
    for path in args.points:
        sources[str(path)] = sha256_file(path)
        for i, row in enumerate(json.loads(path.read_bytes())):
            require(row["input_manifest_sha256"] == inputs.manifest_sha256 and row["test_sha256"] == test
                    and row["split"] == "test" and row["beam_normalization"] == "eligible_children"
                    and row["exclude_seen_items"] and row["constrain_valid_sequences"]
                    and row["num_beams"] >= row["num_return_sequences"] == 20, f"Bad test protocol in {path}")
            rec = path.parent / row["tag"] / "recommendations.parquet"
            row.update(source=str(path), entry=i, weight=row["omega"], dump_verified=False,
                       variant=row["run"].split("/")[0])
            if row.get("fixed_omega") is not None:
                row.update(variant="fixed", weight=row["fixed_omega"])
            if rec.is_file():
                require(sha256_file(rec) == row["rec_sha256"], f"Checksum mismatch in {rec}")
                top = metrics.read_top(rec, 20, exclude_seen=True)
                scores = metrics.score(top)
                for k, v in scores.items():
                    require(math.isclose(v, row[k], abs_tol=1e-10), f"Metric mismatch {k} in {rec}")
                extra = catalog.score(top)
                for k, v in extra.items():
                    if k in row:
                        require(math.isclose(v, row[k], abs_tol=2e-6), f"Metric mismatch {k} in {rec}")
                row.update(extra, dump_verified=True)
            rows.append(row)
        print(len(rows), path, flush=True)
    points = pd.DataFrame(rows)
    require(points.sft_sha256.nunique() == 1, "Mismatched initial weights")
    points.to_csv(output/"points.csv", index=False)
    fronts = summarize(points)
    fronts.to_csv(output/"fronts.csv", index=False)
    fronts.groupby(KEY, dropna=False).hv.agg(["mean", "std", "count"]).to_csv(output/"summary.csv")
    (output/"manifest.json").write_text(json.dumps(dict(sources=sources, program=sha256_file(__file__),
        bundle=inputs.manifest_sha256, test=test, verified=int(points.dump_verified.sum()), total=len(points),
        metrics=sha256_file(Path(__file__).resolve().parents[2]/"flowrec/evaluation/mogfn_metrics.py")), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--points", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report(p.parse_args())
