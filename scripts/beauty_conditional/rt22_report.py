"""Pair selected Pilot 2.2 results with the authenticated frozen normalized Beam-100 controls."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from flowrec.evaluation.topk_recommendations import sha256_file
from .evaluate import OMEGAS, _bootstrap_points, _difference, hypervolume
from .inputs import ROOT
from .rt_report import check, read, selection_audit
from .rt21_report import GRIDS, audit_point, frozen_points

ARMS=("vg_sas","vg_self","grpo_mix","snis_ce")
METRICS=("ndcg","novelty","ild","tail_ndcg")


def selected(root,name,manifest_hash):
    folder=root/"training"/name
    r=read(folder/"result.json")
    c=read(folder/"config.json")
    done=read(folder/"complete.json")
    check(sha256_file(root/"manifest.json")==manifest_hash and c["input_manifest_sha256"]==manifest_hash,
          f"{name} input provenance differs")
    h=r["checkpoint_sha256"]
    check(h==done["checkpoint_sha256"]==sha256_file(folder/"best.pt") and
          done["test_points"]==12 and done["test_users"]==22363 and r["steps"]==8000 and
          c["normalized"] and c["base_lr"]==0 and c["method"]==name,
          f"{name} training receipt mismatch")
    budget=selection_audit(folder,name,r["best_step"],c)
    points=[]
    for split,directory,decoders in (
        ("validation",folder/f"step-{r['best_step']}"/name/"validation",["beam"]),
        ("test",root/"test"/name/"test",["beam","sample"])):
        want={(k,w) for k in decoders for w in OMEGAS}
        for path in sorted(directory.glob("*/point.json")):
            p=read(path)
            check(p["checkpoint"]==h and p["run"]==name and p["split"]==split,f"Wrong point: {path}")
            want.remove((p["decoder"],p["omega"]))
            points.append(dict(p,directory=str(path.parent),train_seed=r["seed"],best_step=r["best_step"]))
        check(not want,f"Incomplete grid for {name} {split}")
    anchor=c["anchor_provenance"]
    preparation=anchor["elapsed_seconds"] if name=="vg_self" else anchor["dense_preparation_seconds"]
    timing=dict(**budget,method=name,train_seed=r["seed"],best_step=r["best_step"],checkpoint_sha256=h,
                train_seconds=r["training_seconds"],update_ms=1000*r["training_seconds"]/r["steps"],
                validation_seconds=r["validation_seconds"],trainable_parameters=c["trainable_parameters"],
                train_anchor_sha256=anchor["sha256"],anchor_preparation_seconds=preparation,
                anchor_preparation_device=anchor["device"])
    return points,timing


def rank_matrix(p):
    rows=pd.read_parquet(Path(p["directory"])/"recommendations.parquet",columns=["user_id","rank","item_id"])
    return rows.pivot(index="user_id",columns="rank",values="item_id").sort_index()


def analyse(rows,manifest,digest,draws,seed):
    summary,contrasts,endpoint,extensions=[],[],[],[]
    for split in ("validation","test"):
        points=[r for r in rows if r["split"]==split]
        reference=None
        values=[]
        groups={}
        orderings=set()
        for i,p in enumerate(points):
            orderings.add(audit_point(p,digest,manifest))
            users=pd.read_parquet(Path(p["directory"])/"users.parquet",
                columns=["user_id","target_item_id","tail","ndcg","novelty","ild"]).set_index("user_id").sort_index()
            identity=users[["target_item_id","tail"]]
            if reference is None:
                reference=identity
            check(identity.equals(reference),f"Different paired user/target/tail in {p['directory']}")
            vals=users[["ndcg","novelty","ild"]].to_numpy(dtype=float)
            values.append(np.column_stack((vals,users.ndcg*users["tail"])))
            if p["decoder"]=="rerank":
                for g,alphas in GRIDS.items():
                    if p["alpha"] in alphas:
                        groups.setdefault(("frozen",g),[]).append(i)
            else:
                groups.setdefault((p["run"],p["decoder"]),[]).append(i)
        check(len(orderings)==1,f"Different user iteration order on {split}")
        boot=_bootstrap_points(np.stack(values,axis=1),reference["tail"].to_numpy(),draws,seed)
        coords=np.array([[r[k] for k in METRICS] for r in points])
        group_values={}
        for (run,decoder),ix in groups.items():
            hv=hypervolume(coords[ix,:2]); errors=np.array([hypervolume(rep[ix,:2]) for rep in boot])
            group_values[run,decoder]=(hv,errors)
            summary.append(dict(split=split,run=run,decoder=decoder,points=len(ix),users=len(reference),
                hv=hv,ndcg_grid_mean=coords[ix,0].mean(),novelty_grid_mean=coords[ix,1].mean(),
                ild_grid_mean=coords[ix,2].mean(),tail_ndcg_grid_mean=coords[ix,3].mean()))
        for key in groups:
            run,decoder=key
            if run=="frozen":
                continue
            ix=groups[key]
            h,reps=group_values[key]
            for ref in list(("frozen",grid) for grid in GRIDS)+[(r,decoder) for r in ARMS if r<run and (r,decoder) in groups]:
                jx=groups[ref]
                rh,rreps=group_values[ref]
                for metric,diff,samples in [
                    ("hv",h-rh,reps-rreps),("ild_grid_mean",coords[ix,2].mean()-coords[jx,2].mean(),
                                             boot[:,ix,2].mean(1)-boot[:,jx,2].mean(1))]:
                    contrasts.append(_difference("/".join(key),"/".join(ref),metric,diff,samples,split,draws,seed))
                if ref[0]=="frozen":
                    both=ix+jx
                    added=hypervolume(coords[both,:2])-rh
                    gain=np.array([hypervolume(rep[both,:2]) for rep in boot])-rreps
                    extensions.append(_difference("/".join(key),"/".join(ref),"union_hv_gain",added,gain,split,draws,seed))
            a=next(j for j in ix if points[j]["omega"]==1)
            b=groups["frozen",decoder][0]
            m1,m2=rank_matrix(points[a]),rank_matrix(points[b])
            check(m1.index.equals(m2.index),"Different frozen endpoint users")
            matches=(m1.to_numpy()==m2.to_numpy())
            overlap=(m1.to_numpy()[:,:,None]==m2.to_numpy()[:,None,:]).any(axis=2)
            result=dict(split=split,run=run,decoder=decoder,rank_agreement=matches.mean(),
                top10_overlap=overlap.mean(),users_all_ranks_equal=int(matches.all(axis=1).sum()),
                total_users=len(matches))
            for k,metric in enumerate(METRICS):
                d=_difference(run,"frozen",metric,coords[a,k]-coords[b,k],boot[:,a,k]-boot[:,b,k],split,draws,seed)
                for col in ("difference","lower95","upper95"):
                    result[metric+"_"+col]=d[col]
            endpoint.append(result)
    return tuple(map(pd.DataFrame,(summary,contrasts,endpoint,extensions)))


def report(root,baseline,arm_roots,features,draws=1000,seed=42):
    manifest=read(baseline/"manifest.json"); digest=sha256_file(baseline/"manifest.json")
    check(sha256_file(features)==manifest["output_sha256"]["item_features.parquet"],"Wrong novelty file")
    novelty=np.r_[0.,pd.read_parquet(features).sort_values("item_id").novelty.to_numpy(np.float64)]
    points=[]
    for split in ("validation","test"):
        frozen,_=frozen_points(baseline,split,manifest,digest,novelty)
        points.extend(frozen)
    timing=[]
    for arm in ARMS:
        add,t=selected(arm_roots.get(arm,root),arm,digest)
        points.extend(add);timing.append(t)
    check(len(points)==98,"Incomplete selected/frozen grids")
    out=root/"report";out.mkdir(parents=True,exist_ok=True)
    stats,contrasts,endpoints,ext=analyse(points,manifest,digest,draws,seed)
    stats.to_csv(out/"grid_summary.csv",index=False);contrasts.to_csv(out/"paired_hv_ild.csv",index=False)
    endpoints.to_csv(out/"omega1_vs_frozen.csv",index=False);ext.to_csv(out/"front_extension.csv",index=False)
    pd.DataFrame(points).to_csv(out/"all_points.csv",index=False)
    test=pd.DataFrame(points).query("run != 'frozen' and split == 'test'").sort_values(["run","decoder","omega"])
    test[["run","decoder","omega",*METRICS]].to_csv(out/"test_omega_grid.csv",index=False)
    pd.DataFrame(timing).to_csv(out/"training_timing.csv",index=False)
    lines=["# Beauty 2014 LOO · Pilot 2.2", "",
        "These four runs trained adapters against the same frozen TIGER distribution tilted by "
        "eight times (1−ω) times log novelty. Frozen rerank controls reuse the normalized "
        "Beam-100 pools from Pilot 2.1. All comparisons use 22,363 paired users per split.", "",
        "| Model or B0b grid | Validation Beam HV | Test Beam HV | Test Sample HV | Test Beam ILD | Test Sample ILD |",
        "|---|---:|---:|---:|---:|---:|"]
    for grid in GRIDS:
        d=stats.loc[stats.run.eq("frozen")&stats.decoder.eq(grid)].set_index("split")
        lines.append(f"| Frozen B0b, {grid} | {d.loc['validation','hv']:.6f} | {d.loc['test','hv']:.6f} | — | {d.loc['test','ild_grid_mean']:.5f} | — |")
    for run in ARMS:
        d=stats.loc[stats.run.eq(run)].set_index(["split","decoder"])
        v,b,s=d.loc["validation","beam"],d.loc["test","beam"],d.loc["test","sample"]
        lines.append(f"| {run} | {v.hv:.6f} | {b.hv:.6f} | {s.hv:.6f} | {b.ild_grid_mean:.5f} | {s.ild_grid_mean:.5f} |")
    lines += ["","## Test differences from matched B0b","",
        f"Bounds give the 95% percentile interval from {draws:,} paired user resamples. "
        "Each replicate recomputes HV from all grid points. The matched B0b grid uses α=8(1−ω).",
        "", "| Method | Decoder | Δ HV [95% CI] | Δ ILD [95% CI] |","|---|---|---:|---:|"]
    for left,g in contrasts.loc[contrasts.split.eq("test")&contrasts.right.eq("frozen/matched_6")].groupby("left"):
        vals=g.set_index("metric")
        def cell(k):
            r=vals.loc[k]
            return f"{r.difference:+.6f} [{r.lower95:+.6f}, {r.upper95:+.6f}]"
        run,dec=left.split("/")
        lines.append(f"| {run} | {dec} | {cell('hv')} | {cell('ild_grid_mean')} |")
    lines.extend(["", "## Selection, timing and frozen endpoint", "",
        "| Arm | Chosen step | Training s | ms/update | Validation s | Beam endpoint rank agreement | Sample endpoint rank agreement |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    check_eps=endpoints.loc[endpoints.split.eq("test")].set_index(["run","decoder"])
    for t in timing:
        run=t["method"]
        b=check_eps.loc[(run,"beam"),"rank_agreement"];v=check_eps.loc[(run,"sample"),"rank_agreement"]
        lines.append(f"| {run} | {t['best_step']} | {t['train_seconds']:.1f} | {t['update_ms']:.1f} | "
                     f"{t['validation_seconds']:.1f} | {b:.3%} | {v:.3%} |")
    self_anchor=next(t for t in timing if t["method"]=="vg_self")
    sas_anchor=next(t for t in timing if t["method"]=="vg_sas")
    lines += ["", f"The SASRec-free arm drew five policy samples and used the train-history frozen "
        f"Beam-100 novelty-tilted winner, a tail draw and the observed target. Offline Beam preparation "
        f"took {self_anchor['anchor_preparation_seconds']:.1f} s on {self_anchor['anchor_preparation_device']}. "
        f"The other three arms shared the previous SASRec shortlist, originally prepared in "
        f"{sas_anchor['anchor_preparation_seconds']:.1f} s on {sas_anchor['anchor_preparation_device']}."]
    lines.extend(["","The ω=1 check compares each actual ranked list against frozen T=1 with the same decoder. "
        "Training used a single seed. Both validation opportunities used Beam-10; selected checkpoints "
        "were evaluated on test with both Beam-10 and Sample-10.", "",
        "[All per-ω test metrics](test_omega_grid.csv) · [Paired method contrasts](paired_hv_ild.csv) · "
        "[Endpoint agreement](omega1_vs_frozen.csv) · [Added HV](front_extension.csv) · "
        "[Checkpoint selection and training time](training_timing.csv) · [All points](all_points.csv)", ""])
    (out/"experiment-report.md").write_text("\n".join(lines))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--run-root",action="append",default=[],metavar="METHOD=SOURCE")
    p.add_argument("--features",type=Path,default=ROOT/"artifacts/beauty_conditional_20261203/inputs/item_features.parquet")
    p.add_argument("--bootstrap-draws",type=int,default=1000)
    a=p.parse_args()
    roots={k:Path(v) for k,v in (s.split("=",1) for s in a.run_root)}
    check(set(roots).issubset(ARMS),"Unknown run-root method")
    print(report(a.root,a.baseline,roots,a.features,a.bootstrap_draws))
