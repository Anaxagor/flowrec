"""Reporting uses synthetic points in pytest's temporary namespace only."""
import json
import numpy as np
import pandas as pd
import pytest

from scripts.mor_amazon import report as r


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_hv_interpolation_and_rubin():
    # Middle point (.25,.4) is dominated by (.3,.5).
    pts = np.array([[.4,.3],[.25,.4],[.3,.5],[.1,.7],[.3,.49]])
    assert r.hv(pts) == pytest.approx(.20)
    assert r.hv(pts,.25) == pytest.approx(.10)
    assert r.matched(pts,.4) == pytest.approx(.35)
    assert r.matched(pts,.6) == pytest.approx(.2)
    assert np.isnan(r.matched(pts,.8))
    # A perfectly paired common user perturbation remains in the mean across seeds.
    z = np.linspace(-.2,.2,1000)
    pairs = {s: (d, d+z) for s,d in zip(r.SEEDS,(.01,.02,.03))}
    result = r.inference(pairs)
    assert result["total_variance"] == pytest.approx(z.var(ddof=1) + 4/3 * .01**2)
    assert result["user_ci_low"] == pytest.approx(np.quantile(z,.025)+.02)
    assert result["positive_seeds"] == 3
    assert "mean_delta" not in r.inference({42:pairs[42],44:pairs[44]})
    assert "seed_variance" not in r.inference({None:pairs[42]},deterministic=True)
    rows = [dict(family="secondary", p_raw=p) for p in [.03,.01]]
    rows += [dict(family="secondary"),dict(family="co_primary",p_raw=.01)]
    r.holm(rows)
    assert [row.get("p_holm") for row in rows] == [.06,.03,None,None]


def synthetic_cell(root):
    d,b,split = "beauty","tiger","test"
    cell = root/d/b
    receipt = root/"inputs"/d/"manifest.json"
    n = 6
    write_json(receipt,dict(dataset=d,catalog_items=120,splits={split:{"examples":n}}))
    digest = r.sha256_file(receipt)
    users = [f"synthetic-{i}" for i in range(n)]
    raw = pd.DataFrame(dict(user_id=users,item_ids=[list(range(1,101))]*n))
    pool = cell/"controls"/r.SFT/split/"beam100.parquet"
    pool.parent.mkdir(parents=True)
    raw.to_parquet(pool,index=False)
    write_json(pool.with_suffix(".json"),dict(users=n,input_sha256=digest,width=100))
    write_json(cell/"controls/beam-complete.json",dict(dataset=d,backbone=b,exact=False,input_sha256=digest))
    write_json(cell/"controls/exact-complete.json",dict(dataset=d,backbone=b,exact=True,input_sha256=digest))
    for method, seeds, grid in ((r.SFT,[None],[None]),(r.BEAM,[None],r.OMEGAS),
                                (r.EXACT,[None],r.OMEGAS),(r.M1,r.SEEDS,r.OMEGAS)):
        for seed in seeds:
            checkpoint = digest if seed is None else str(seed)
            if seed is None:
                base = cell/"controls"
            else:
                folder = cell/"runs"/method/f"seed-{seed}"
                write_json(folder/"config.json",dict(dataset=d,backbone=b,seed=seed,method=method,
                                                     input_manifest_sha256=digest,eval_seed=42))
                write_json(folder/"complete.json",dict(dataset=d,backbone=b,method=method,seed=seed,
                                                       checkpoint_sha256=checkpoint))
                write_json(folder/"selection.json",dict(checkpoint_sha256=checkpoint))
                base=folder/"selected"
            for w in grid:
                path = base/method/split/("beam" if w is None else f"beam_omega-{w:g}")
                path.mkdir(parents=True)
                pref = 1. if w is None else w
                boost = 0 if seed is None else .01*(seed-41)
                data = pd.DataFrame(dict(user_id=users,item_ids=[[*range(1,10),110]]*n,target_item_id=[10]*n,
                     tail=[True,False]*3,ndcg=.12+.08*pref+np.arange(n)*.003+boost,
                     novelty=.65-.28*pref+np.arange(n)*.002, ild=.51+np.arange(n)*.003))
                data.sample(frac=1,random_state=seed or 99).to_parquet(path/"users.parquet",index=False)
                data[["user_id","item_ids"]].explode("item_ids").to_parquet(path/"recommendations.parquet",index=False)
                write_json(path/"recommendations.parquet.manifest.json",{})
                write_json(path/"point.json",dict(schema=1,dataset=d,backbone=b,run=method,split=split,
                    decoder="beam",omega=w,seed=42,normalized=True,checkpoint=checkpoint,input_manifest_sha256=digest,
                    users=n,seconds=.1,ndcg=data.ndcg.mean(),novelty=data.novelty.mean(),ild=data.ild.mean(),
                    tail_ndcg=data.loc[data["tail"],"ndcg"].mean(),coverage=10/120))
    return cell


def test_partial_complete_synthetic_reports(tmp_path):
    cell = synthetic_cell(tmp_path)
    dest = r.generate(tmp_path, tmp_path/"synthetic-report", draws=32)
    rows = pd.read_csv(dest/"contrasts_holm_rubin.csv")
    primary = rows[(rows.family=="co_primary")&(rows.left==r.M1)&(rows.metric=="HV_00")&(rows.backbone=="tiger")&
                   (rows.dataset=="beauty")].iloc[0]
    assert primary.status=="complete" and primary.positive_seeds==3 and primary["delta_44"]>primary["delta_42"]>0
    controls = rows[(rows.family=="oracle_pruning") & (rows.status=="deterministic_control")]
    assert len(controls)>=2 and controls.mean_delta.eq(0.).all()
    points = pd.read_csv(dest/"per_seed_points.csv")
    assert np.allclose(points.outside_beam100_share,.1)
    assert points.single_query_seconds.isna().all()
    for fig in ["pareto.png","diversity.png","oracle.png"]:
        assert (dest/fig).stat().st_size>100
    with pytest.raises(FileExistsError):
        r.generate(tmp_path,dest,draws=32)
    (cell/"runs"/r.M1/"seed-44"/"complete.json").unlink()
    second = r.generate(tmp_path,tmp_path/"synthetic-partial",draws=16)
    data = pd.read_csv(second/"contrasts_holm_rubin.csv")
    partial = data[(data.family=="co_primary")&(data.left==r.M1)&(data.metric=="HV_00")&
                   (data.dataset=="beauty")&(data.backbone=="tiger")].iloc[0]
    assert partial.available_pairs == 2 and np.isnan(partial.mean_delta) and np.isnan(partial.delta_44)
    assert (second/"amortization_vs_fixed_and_soup.csv").exists()
