"""Beauty validation, paired randomized replacements of ranks 7 and 8."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def run(root, beam, output):
    val = pd.read_parquet(root / "validation.parquet")
    val.index = val.raw_user_id.astype(str)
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
    history = np.zeros((len(val),20),dtype=int)
    for i, ids in enumerate(val.history_item_ids):
        ids = ids[-20:]
        history[i,:len(ids)] = ids
    target = val.target_item_id.to_numpy()[:,None]
    discount = 1/np.log2(np.arange(2,12))
    def score(a):
        ndcg = float(((a==target)*discount).sum(1).mean())
        novelty = float(v[a].mean())
        return dict(ndcg=ndcg,coverage=float((np.bincount(a.ravel(),minlength=n+1)>0).sum()/n),
                    novelty=novelty,hv=ndcg*novelty)
    initial = score(src)
    ref = json.loads((beam/"point.json").read_text())
    for k in ("ndcg","novelty"):
        assert abs(initial[k]-ref[k])<1e-8
    forbidden = np.concatenate([history,src], axis=1)
    results = []
    for name,w in [("uniform",np.ones(n)),("inverse",1/np.maximum(features.pop_train.to_numpy(),1))]:
        cdf = np.cumsum(w,dtype=float)
        cdf /= cdf[-1]
        for seed in range(42,142):
            rng = np.random.default_rng(seed)
            a = src.copy()
            for rank in [6,7]:
                idx = np.arange(len(a))
                while len(idx):
                    proposed = np.searchsorted(cdf,rng.random(len(idx)),side="right")+1
                    bad = (forbidden[idx]==proposed[:,None]).any(1)
                    if rank==7:
                        bad |= a[idx,6]==proposed
                    a[idx,rank] = proposed
                    idx = idx[bad]
            results.append(dict(method=name,seed=seed,**score(a)))
    df = pd.DataFrame(results)
    df.to_csv(output/"draws.csv",index=False)
    report = dict(users=len(src),catalog=n,initial=initial,means=df.groupby("method").mean().drop(columns="seed").to_dict("index"),
                  sd=df.groupby("method").std().drop(columns="seed").to_dict("index"))
    (output/"replacements.json").write_text(json.dumps(report,indent=2))
    print(report)

if __name__=="__main__":
    import sys
    run(*map(Path,sys.argv[1:]))
