"""Audit Pilot 2.1 using two predeclared grids from the same normalized frozen Beam-100."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import ALPHAS, OMEGAS, write_report
from scripts.beauty_conditional.inputs import ROOT
from scripts.beauty_conditional.rt_report import (
    RT, SPLITS, check, collect_selected, contrasts_with_b0b, endpoint_report, read,
)

MATCHED = tuple(round(8*(1-w), 1) for w in OMEGAS)
GRIDS = {"standard_7": tuple(ALPHAS), "matched_6": MATCHED}


def norm_receipt(meta, digest):
    check(meta.get("beam_normalization") == meta.get("token_normalization") == "eligible_children",
          "A receipt uses a different token-probability normalization")
    check(meta["input_manifest_sha256"] == digest and meta["history_policy"] == "exclude_observed_history",
          "Input manifest or history policy mismatch")
    check(meta["seed"] == 42 and meta["dataset_size"] == 22363 and meta["batch_size"] == 512,
          "Evaluation population, batch size or seed mismatch")


def frozen_points(root, split, meta, digest, novelty):
    dest = root / "frozen" / split
    pool_path = dest / "beam100.parquet"
    receipt = read(pool_path.with_suffix(".parquet.manifest.json"))
    norm_receipt(receipt, digest)
    checkpoint = meta["input_sha256"]["tiger_checkpoint"]
    check(receipt["checkpoint"] == checkpoint and receipt["width"] == 100 and receipt["temperature"] == 1,
          "Frozen candidate pool mismatch")
    pool = pd.read_parquet(pool_path).set_index("user_id", verify_integrity=True).sort_index()
    ids = np.stack(pool.item_ids)
    scores = np.stack(pool.log_probabilities).astype(np.float64)
    history = np.stack(pool.history)
    check(ids.shape == scores.shape == (22363,100) and np.isfinite(scores).all() and
          ((1 <= ids) & (ids <= meta["catalog_items"])).all() and
          (np.diff(np.sort(ids, axis=1),axis=1) > 0).all() and
          not (ids[:,:,None] == history[:,None,:]).any(), "Invalid frozen Beam-100")
    allowed = set().union(*GRIDS.values())
    expected = {("rerank", float(a)) for a in allowed} | {("beam",1.0),("sample",1.0)}
    points = []
    for path in sorted(dest.glob("*/point.json")):
        row = read(path)
        key = (row["decoder"], float(row["alpha"] if row["decoder"] == "rerank" else row["temperature"]))
        check(key in expected, f"Extra or duplicate frozen point {path}")
        expected.remove(key)
        check(row["run"] == "frozen" and row["split"] == split and row["checkpoint"] == checkpoint,
              f"Wrong frozen evaluation at {path}")
        if key[0] == "rerank":
            frame = pd.read_parquet(path.parent/"recommendations.parquet", columns=["user_id","rank","item_id"])
            actual = frame.pivot(index="user_id",columns="rank",values="item_id").loc[pool.index,range(1,11)]
            utility = scores + key[1]*np.log(novelty[ids])
            order = np.argsort(-utility,axis=1,kind="stable")[:,:10]
            predicted = np.take_along_axis(ids,order,axis=1)
            check(np.array_equal(predicted,actual.to_numpy()), f"Independent B0b rerank mismatch at {path}")
        points.append(dict(row, directory=str(path.parent), training_seed=None, checkpoint_step=None))
    check(not expected, f"Missing frozen points {expected} in {dest}")
    return points, pool_path


def audit_point(row, digest, manifest):
    norm_receipt(row, digest)
    folder = Path(row["directory"])
    top = read(folder/"recommendations.parquet.manifest.json")
    norm_receipt(top,digest)
    check(all(row[k] == top[k] for k in ("checkpoint","run","split","decoder","omega","alpha","temperature","batch_size")),
          f"Top-k identity differs at {folder}")
    check(row["users"] == top["num_users"] == 22363 and top["num_rows"] == 223630 ==
          pq.ParquetFile(folder/"recommendations.parquet").metadata.num_rows, f"Incomplete top-k at {folder}")
    df = pd.read_parquet(folder/"users.parquet",columns=["user_id","ndcg","tail","novelty","ild"])
    tail = df.loc[df["tail"],"ndcg"]
    check(df.user_id.nunique() == len(df) == row["users"] and len(tail) == manifest["tail_cohorts"][row["split"]],
          f"User population differs at {folder}")
    np.testing.assert_allclose([df.ndcg.mean(),df.novelty.mean(),df.ild.mean(),tail.mean()],
                               [row[k] for k in ("ndcg","novelty","ild","tail_ndcg")],rtol=2e-6,atol=1e-8)


    return hashlib.sha256(json.dumps(df.user_id.tolist(),separators=(",",":")).encode()).hexdigest()


def compare(grid, rows, output, pools, draws, seed):
    write_report(rows, output, pools=pools, bootstrap_draws=draws, seed=seed)
    summary = pd.read_csv(output/"summary.csv").assign(grid=grid)
    paired = pd.read_csv(output/"paired_bootstrap.csv")
    direct = paired.loc[paired.left.str.startswith("rt_") & paired.metric.isin(["hv","ild_grid_mean"])].copy()
    extra = pd.DataFrame(contrasts_with_b0b(rows,draws,seed))
    direct = pd.concat([direct,extra],ignore_index=True).assign(grid=grid)
    # Omega=1 is a comparison to frozen T=1 with the same decoder.
    anchor = []
    for run in RT:
        for decoder in ("beam","sample"):
            left = next(r for r in rows if r["run"]==run and r["decoder"]==decoder and r["omega"]==1)
            right = next(r for r in rows if r["run"]=="frozen" and r["decoder"]==decoder)
            l = f"{run}/{Path(left['directory']).name}"
            r = f"frozen/{Path(right['directory']).name}"
            anchor.append(paired.loc[paired.left.eq(l) & paired.right.eq(r) &
                          paired.metric.isin(["ndcg","novelty","tail_ndcg","ild"])])
    return summary, direct, pd.concat(anchor,ignore_index=True)


def matched_coordinates(learned, frozen, output):
    paired = pd.read_csv(output/"matched_6/paired_bootstrap.csv")
    rows = []
    for point in learned:
        alpha = round(8*(1-point["omega"]),1)
        matched = next(r for r in frozen if r["split"] == point["split"] and r["alpha"] == alpha)
        lid = f"{point['run']}/{Path(point['directory']).name}"
        rid = f"frozen/{Path(matched['directory']).name}"
        tests = paired.loc[paired.left.eq(lid) & paired.right.eq(rid) & paired.split.eq(point["split"])].set_index("metric")
        row = dict(run=point["run"],split=point["split"],decoder=point["decoder"],omega=point["omega"],alpha=alpha)
        for metric in ("ndcg","novelty","ild","tail_ndcg"):
            diff = tests.loc[metric]
            row.update({metric:point[metric], "b0b_"+metric:matched[metric],
                        "delta_"+metric:diff.difference, "lower95_"+metric:diff.lower95,
                        "upper95_"+metric:diff.upper95})
        rows.append(row)
    pd.DataFrame(rows).to_csv(output/"matched_coordinates.csv",index=False)


def anchor_overlap(points, output):
    def ranks(row):
        df=pd.read_parquet(Path(row["directory"])/"recommendations.parquet",columns=["user_id","rank","item_id"])
        return df.pivot(index="user_id",columns="rank",values="item_id").sort_index()
    result=[]
    for split in SPLITS:
        for decoder in ("beam","sample"):
            anchor=next(r for r in points if (r["split"],r["decoder"],r["run"])==(split,decoder,"frozen"))
            base=ranks(anchor)
            for run in RT:
                point=next(r for r in points if (r["split"],r["decoder"],r["run"],r["omega"])==(split,decoder,run,1))
                fit=ranks(point).loc[base.index].to_numpy()
                old=base.to_numpy()
                overlap=(fit[:,:,None]==old[:,None,:]).any(axis=2).sum(axis=1)
                result.append(dict(run=run,split=split,decoder=decoder,omega=1,
                    mean_overlap_at_10=overlap.mean()/10,mean_jaccard=(overlap/(20-overlap)).mean(),
                    rank_agreement=(fit==old).mean(),top1_agreement=(fit[:,0]==old[:,0]).mean()))
    pd.DataFrame(result).to_csv(output/"omega1_recommendation_agreement.csv",index=False)


def final_tables(out):
    """Add the copyable test table and the joint-front result to the English report."""
    md=out/"experiment-report.md"
    title="## Copyable test results"
    prev=md.read_text().split("\n"+title,1)[0].rstrip()
    coords=pd.read_csv(out/"matched_coordinates.csv")
    test=coords.loc[coords.split.eq("test")]
    wide=test.pivot(index=["decoder","omega"],columns="run",values=["ndcg","novelty","ild"])
    columns=["decoder","omega"]
    copy=wide.index.to_frame(index=False)
    for run in RT:
        for metric in ("ndcg","novelty","ild"):
            name=run+"_"+metric
            copy[name]=wide[metric,run].to_numpy()
            columns.append(name)
    copy.to_csv(out/"test_omega_grid.csv",index=False)
    lines=[prev,"",title,"","[Test grid as CSV](test_omega_grid.csv). Each metric is measured at rank 10.",
        "", "| Decoder | ω | VarGrad NDCG | VarGrad novelty | VarGrad ILD | GRPO NDCG | GRPO novelty | GRPO ILD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in copy[columns].itertuples(index=False,name=None):
        lines.append("| "+" | ".join([row[0],f"{row[1]:g}",*(f"{v:.6f}" for v in row[2:])])+" |")
    lines.extend(["","## Contribution to the frozen frontier","",
        "This test compares the union of each trained Beam grid and B0b with the same B0b alone. "
        "It quantifies additional operating points even when the trained grid has lower standalone HV.","",
        "| B0b grid | Model | Beam points beyond B0b | Added HV [95% CI] |",
        "|---|---|---:|---:|"])
    for grid in GRIDS:
        ext=pd.read_csv(out/grid/"front_extension.csv")
        for r in ext.loc[ext.split.eq("test")&ext.decoder.eq("beam")&ext.baseline.eq("B0b")].itertuples():
            lines.append(f"| {grid} | {r.run} | {r.points_beyond_baseline}/{r.points} | "
                         f"{r.added_hv:+.6f} [{r.lower95:+.6f}, {r.upper95:+.6f}] |")
    md.write_text("\n".join(lines)+"\n")


def report(root, features, draws=1000, seed=42):
    root = root.resolve()
    manifest = read(root/"manifest.json")
    digest = sha256_file(root/"manifest.json")
    check(sha256_file(features)==manifest["output_sha256"]["item_features.parquet"],"Wrong novelty table")
    table = pd.read_parquet(features).sort_values("item_id")
    check(np.array_equal(table.item_id,np.arange(1,manifest["catalog_items"]+1)), "Wrong item order")
    novelty = np.r_[0.,table.novelty.to_numpy(dtype=np.float64)]
    points,pools = [],{}
    for split in SPLITS:
        frozen, pools[split] = frozen_points(root,split,manifest,digest,novelty)
        points.extend(frozen)
    learned,timings = collect_selected(root,RT,digest)
    points.extend(learned)
    ordering={split:set() for split in SPLITS}
    for row in points:
        ordering[row["split"]].add(audit_point(row,digest,manifest))
    check(all(len(x)==1 for x in ordering.values()), "Different evaluation user order across points")
    check(len(points)==74,"Incomplete unique production evaluation grids")
    out = root/"report"
    out.mkdir(exist_ok=True)
    stats, contrasts, anchors = [],[],None
    for name, grid in GRIDS.items():
        subset = [r for r in points if r["decoder"] != "rerank" or r["alpha"] in grid]
        summary,direct,anchors = compare(name,subset,out/name,pools,draws,seed)
        stats.append(summary)
        contrasts.append(direct)
    stats = pd.concat(stats,ignore_index=True)
    contrasts = pd.concat(contrasts,ignore_index=True)
    stats.to_csv(out/"grid_summary.csv",index=False)
    contrasts.to_csv(out/"paired_hv_ild.csv",index=False)
    anchors.to_csv(out/"omega1_vs_frozen.csv",index=False)
    matched_coordinates(learned, [r for r in points if r["run"]=="frozen"], out)
    anchor_overlap(points, out)
    pd.DataFrame(timings).to_csv(out/"training_timing.csv",index=False)
    pd.DataFrame(points).to_csv(out/"unique_points.csv",index=False)
    endpoint_report(learned,draws,seed).to_csv(out/"omega_endpoints.csv",index=False)
    (out/"audit.json").write_text(json.dumps(dict(unique_points=len(points), matched_alpha_by_omega=list(zip(OMEGAS,MATCHED)),
        standard_alpha=list(ALPHAS), user_count=22363, checked_topk_rows=len(points)*223630,
        ordered_user_ids_sha256={k:next(iter(v)) for k,v in ordering.items()},
        normalized_pool_sha256={k:sha256_file(v) for k,v in pools.items()},
        independent_frozen_rerank="all eleven distinct alphas; all 22363 users in each split; exact ranked equality",
        bootstrap_draws=draws,bootstrap_seed=seed,input_manifest_sha256=digest),indent=2)+"\n")
    lines=["# Beauty 2014 LOO · Pilot 2.1", "",
           "Beam scores sum token log probabilities after normalizing over eligible children at each prefix. "
           "Frozen B0b reranks one normalized Beam-100 pool per user. Both grids use the same pool. "
           "The standard grid contains seven α values. The matched grid contains six, with α = 8(1−ω).",
           "", "| Method and grid | Decoder | Validation HV | Test HV | Validation ILD | Test ILD |",
           "|---|---|---:|---:|---:|---:|"]
    for grid,run,decoder,label in [
        ("standard_7","frozen","rerank","B0b, standard 7"),
        ("matched_6","frozen","rerank","B0b, matched 6"),
        *(("matched_6",r,d,{"frozen":"Frozen, T=1","rt_vargrad":"RT-VarGrad","rt_grpo":"RT-GRPO"}[r])
          for r in ("frozen",*RT) for d in ("beam","sample"))]:
        f=stats.loc[stats.grid.eq(grid)&stats.run.eq(run)&stats.decoder.eq(decoder)].set_index("split")
        v,t=(f.loc[s] for s in SPLITS)
        lines.append(f"| {label} | {decoder} | {v.hv:.6f} | {t.hv:.6f} | {v.ild_grid_mean:.5f} | {t.ild_grid_mean:.5f} |")
    lines.extend(["","The frozen T=1 rows are single points. "
        "The trained models' HV is computed on all six ω values. The ω=1 diagnostic compares "
        "the trained and frozen models directly with matched decoders.", "",
        "## Paired test differences against B0b", "",
        f"Confidence intervals use {draws:,} paired user resamples with seed {seed}. ILD is averaged "
        "equally over each method’s declared grid.", "",
        "| RT model | Decoder | B0b grid | Δ HV [95% CI] | Δ ILD [95% CI] |", "|---|---|---|---:|---:|"])
    for row_key, df in contrasts.loc[contrasts.split.eq("test") & contrasts.right.eq("frozen/rerank")].groupby(["left","grid"]):
        left,grid=row_key
        metrics=df.set_index("metric")
        def cell(key):
            r=metrics.loc[key]
            return f"{r.difference:+.6f} [{r.lower95:+.6f}, {r.upper95:+.6f}]"
        run,decoder=left.split("/")
        lines.append(f"| {run} | {decoder} | {grid} | {cell('hv')} | {cell('ild_grid_mean')} |")
    lines.extend(["", "## Comparing the trained models", "",
                  "| Test decoder | RT-GRPO − RT-VarGrad, Δ HV [95% CI] | Δ ILD [95% CI] |",
                  "|---|---:|---:|"])
    for decoder in ("beam","sample"):
        pair=contrasts.loc[contrasts.grid.eq("matched_6") & contrasts.split.eq("test") &
                           contrasts.left.eq("rt_grpo/"+decoder) & contrasts.right.eq("rt_vargrad/"+decoder)].set_index("metric")
        cells=[]
        for key in ("hv","ild_grid_mean"):
            r=pair.loc[key]
            cells.append(f"{r.difference:+.6f} [{r.lower95:+.6f}, {r.upper95:+.6f}]")
        lines.append("| " + " | ".join([decoder,*cells])+" |")
    coordinates=pd.read_csv(out/"matched_coordinates.csv")
    testbeam=coordinates.loc[coordinates.split.eq("test")&coordinates.decoder.eq("beam")]
    lines.extend(["","## Matched test grid", "",
        "Each cell lists NDCG@10 / Novelty@10 / ILD@10. At α=0 B0b uses Beam-100’s top ten. "
        "The separate frozen T=1 control uses the same Beam-10 or Sample-10 decoder as the learned endpoint.", "",
        "| ω | α | Frozen B0b | RT-VarGrad Beam | RT-GRPO Beam |", "|---:|---:|---:|---:|---:|"])
    for w, pair in testbeam.groupby("omega"):
        data=pair.set_index("run")
        b=data.loc["rt_vargrad"]
        cells=[f"{b['b0b_'+key]:.5f}" for key in ("ndcg","novelty","ild")]
        models=[" / ".join(f"{data.loc[r,key]:.5f}" for key in ("ndcg","novelty","ild")) for r in RT]
        lines.append("| "+" | ".join([f"{w:g}",f"{b.alpha:g}"," / ".join(cells),*models])+" |")
    lines.extend(["","## Training and selection","",
        "| Model | Seed | Train steps | Batch | Selected step | ms/update | Training s | Validation s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in timings:
        lines.append(f"| {r['run']} | {r['training_seed']} | {r['train_steps']:,} | {r['train_batch']} | "
                     f"{r['best_step']:,} | {1000*r['optimizer_step_seconds']:.1f} | {r['training_seconds']:.1f} | "
                     f"{r['evaluation_seconds']:.1f} |")
    lines.extend(["","The same validation Beam-HV rule selected the evaluated checkpoint for both runs. "
        "Mean Tail NDCG@10 decided between validation checkpoints within 0.0001 of the maximum HV. "
        "The paired intervals describe uncertainty over users for this training seed."])
    lines.extend(["","Pilot 2 used full-vocabulary Beam scores. A cross-pilot change combines decoder scoring "
        "and training changes. The paired CPU diagnostic compares both scoring rules with the same old "
        "checkpoints and validation users; its scope is sensitivity to decoding on that subset.", "",
        "[Unique grid points](unique_points.csv) · [Paired HV and ILD](paired_hv_ild.csv) · "
        "[Equal-coefficient comparisons](matched_coordinates.csv) · [ω=1 against frozen T=1](omega1_vs_frozen.csv) · [ω=1 list agreement](omega1_recommendation_agreement.csv) · [Within-model endpoints](omega_endpoints.csv) · "
        "[Training costs](training_timing.csv) · [Standard-grid fronts](standard_7/fronts.csv) · "
        "[Matched-grid fronts](matched_6/fronts.csv) · [Input and pool audit](audit.json)", ""])
    if (out/"../../decoder_diagnostics/diagnostic.md").is_file():
        lines.extend(["[Fixed-checkpoint validation diagnostic](../../decoder_diagnostics/diagnostic.md)", ""])
    (out/"experiment-report.md").write_text("\n".join(lines))
    final_tables(out)
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--features",type=Path,default=ROOT/"artifacts/beauty_conditional_20261203/inputs/item_features.parquet")
    p.add_argument("--bootstrap-draws",type=int,default=1000)
    args=p.parse_args()
    print(report(args.root,args.features,args.bootstrap_draws))
