"""CPU sweep on fixed Beauty validation or test recommendations."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

def run(root, beam, output, split="validation"):
    val = pd.read_parquet(root / f"{split}.parquet")
    val.index = val.raw_user_id.astype(str)
    assert val.index.is_unique
    features = pd.read_parquet(root / "item_features.parquet").sort_values("item_id")
    n = len(features)
    assert np.array_equal(features.item_id, np.arange(1,n+1))
    v = np.r_[0., features.novelty.to_numpy(dtype=float)]
    rec = pd.read_parquet(beam / "recommendations.parquet")
    assert not rec.in_history.any()
    top = rec.pivot(index="user_id", columns="rank", values="item_id")
    assert list(top.columns)==list(range(1,11)) and len(top)==len(val) and not top.isna().any().any()
    val = val.loc[top.index]
    src = top.to_numpy(dtype=int)
    assert src.min() >= 1 and src.max() <= n
    assert (np.diff(np.sort(src, axis=1), axis=1) > 0).all()
    history = np.zeros((len(val),20),dtype=int)
    for i, ids in enumerate(val.history_item_ids):
        ids = ids[-20:]
        history[i,:len(ids)] = ids
    assert not (src[:,:,None] == history[:,None,:]).any()
    target = val.target_item_id.to_numpy()[:,None]
    tail_targets = np.r_[False,features["tail"].to_numpy()][target[:,0]] if split == "test" else None
    discount = 1/np.log2(np.arange(2,12))
    def score(a):
        per_user = ((a==target)*discount).sum(1)
        ndcg = float(per_user.mean())
        novelty = float(v[a].mean())
        metrics = dict(ndcg=ndcg,coverage=float((np.bincount(a.ravel(),minlength=n+1)>0).sum()/n),
                       novelty=novelty,hv=ndcg*novelty)
        if tail_targets is not None:
            metrics["tail_ndcg"] = float(per_user[tail_targets].mean())
        return metrics
    initial = score(src)
    if split == "test":
        report = json.loads((beam/"metrics.json").read_text())
        manifest = json.loads((beam/"recommendations.parquet.manifest.json").read_text())
        assert report["recommendations"] == manifest
        assert manifest["num_users"] == len(val) and manifest["num_rows"] == 10 * len(val)
        assert manifest["num_beams"] == manifest["top_k"] == 10
        assert manifest["exclude_seen_items"] and manifest["constrain_valid_sequences"]
        metrics = report["metrics"]
        for key in ("ndcg", "coverage"):
            assert abs(initial[key] - metrics[f"test/sft/generation_{key}@10"]) < 1e-8
        assert abs((src==target).any(1).mean() - metrics["test/sft/generation_recall@10"]) < 1e-8
    else:
        ref = json.loads((beam/"point.json").read_text())
        for k in ("ndcg","novelty"):
            assert abs(initial[k]-ref[k])<1e-8
    print(split, len(src), initial)
    forbidden = np.concatenate([history,src], axis=1)
    output.mkdir(parents=True, exist_ok=True)
    sid = json.loads((root/"semantic_ids.json").read_text())
    group = np.r_[-1,[sid[str(i)][0] for i in features.raw_item_id]]
    pop = np.r_[0,features.pop_train.to_numpy()]
    users = np.arange(len(src))
    tail = np.broadcast_to(np.arange(9,4,-1),(len(src),5))
    popular = 9-np.argsort(-pop[src[:,::-1]].astype(float),kind="stable")[:,:5]
    results = []
    for alpha in (0.,.5,1.,2.):
        weights = 1/np.maximum(pop,1).astype(float)**alpha
        for local in (False,True):
            order = np.argsort(group,kind='stable')[1:] if local else np.arange(1,n+1)
            cdf = np.r_[0.,np.cumsum(weights[order])]
            cdf /= cdf[-1]
            if local:
                groups = group[src[users[:,None],tail]]
                lo = cdf[np.searchsorted(group[order],groups)]
                hi = cdf[np.searchsorted(group[order],groups,side='right')]
            for seed in range(42,142):
                rng = np.random.default_rng(seed)
                draws = np.zeros_like(tail)
                for j in range(5):
                    idx = users
                    for attempt in range(16):
                        p = rng.random(len(idx))
                        if local:
                            p = lo[idx,j]+p*(hi[idx,j]-lo[idx,j])
                        y = order[np.searchsorted(cdf,p,side='right')-1]
                        bad = (forbidden[idx]==y[:,None]).any(1)
                        if j:
                            bad |= (draws[idx,:j]==y[:,None]).any(1)
                        draws[idx,j] = y
                        idx = idx[bad]
                        if not len(idx):
                            break
                    for i in idx:
                        candidates = order[group[order]==groups[i,j]] if local else order
                        pool = np.setdiff1d(candidates,np.r_[forbidden[i],draws[i,:j]])
                        draws[i,j] = rng.choice(pool,p=weights[pool]/weights[pool].sum()) if len(pool) else src[i,tail[i,j]]
                if local:
                    assert (group[draws]==groups).all()
                strategies = [('sid_tail',tail)] if local else [('tail',tail),('popular',popular),('rank78',np.broadcast_to([6,7],(len(src),2)))]
                for name,positions in strategies:
                    a = src.copy()
                    for j,r in enumerate(positions.T):
                        a[users,r] = draws[:,j]
                        if name=='rank78' and j==0:
                            continue
                        results.append(dict(method=name,alpha=alpha,k=j+1,seed=seed,
                            changed=(a!=src).sum()/len(src),**score(a)))
                    assert not (np.diff(np.sort(a,axis=1),axis=1)==0).any()
            print(alpha,local,len(results))
    df = pd.DataFrame(results)
    df.to_csv(output/"draws.csv",index=False)
    keys = ['method','alpha','k']
    avg = df.groupby(keys).mean().drop(columns="seed").reset_index()
    avg.loc[len(avg)] = dict(method='sft',alpha=0,k=0,changed=0,**initial)
    avg = avg.sort_values(['ndcg','novelty'],ascending=False)
    avg.to_csv(output/'means.csv',index=False)
    front = avg[avg.novelty>avg.novelty.cummax().shift(fill_value=-1)]
    front.to_csv(output/'front.csv',index=False)
    if split == "validation" and (output.parent / "draws.csv").is_file():
        old = pd.read_csv(output.parent/'draws.csv')
        for name,alpha in [('uniform',0),('inverse',1)]:
            cols = list(initial)
            np.testing.assert_allclose(old[old.method==name][cols],df[(df.method=='rank78')&(df.alpha==alpha)][cols],atol=1e-12,rtol=0)
    print(front.to_string(index=False))
if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("root", "beam", "output"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    run(**vars(parser.parse_args()))
