"""Frozen normalized predictions, Beam-100 tilts and exhaustive, mass-checked eligible catalog oracles."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import time

import pyarrow.parquet as pq
import torch

from scripts.beauty_conditional.evaluate import ALPHAS, OMEGAS, _parquet, _write_json
from scripts.beauty_conditional.train import EligibleTrie, _move, teacher_scores, unique_history, eligible_mask
from .evaluation import evaluate_grid, existing, point_identity, point_path, record_point


def tilted_top(items,logp,novelty,w,kind, sas=None):
    v=novelty[items].double()
    if kind!='raw':
        v=v.clamp_min(.05)
    alpha=8*(1-w)
    score=logp.double() if alpha==0 else logp.double()+alpha*v.log()
    if kind=='sastilt':
        score=score+.5*w*sas
    # Stable ties preserve input ordering: emitted beam rank or catalog item ID.
    top=score.argsort(dim=1,descending=True,stable=True)[:,:10]
    return items.gather(1,top)


@torch.inference_mode()
def exhaustive(model,batch,trie,chunk=32):
    from .models import exhaustive_logp
    history=unique_history(batch)
    scores=exhaustive_logp(model,batch,trie,chunk=chunk)
    valid=eligible_mask(history,trie.n)
    if not torch.equal(scores.isfinite(),valid) or scores.logsumexp(1).abs().max()>2e-5:
        raise ValueError('Exact catalog support or total probability mass mismatch')
    return scores


@torch.inference_mode()
def run(root,dataset,backbone,device,exact=False):
    from .inputs import load_inputs
    from .models import decode
    inputs=load_inputs(dataset,backbone,root=root)
    cell=Path(root)/dataset/backbone
    out=cell/'controls'
    model=inputs.model.to(device).eval()
    teacher=inputs.teacher.to(device).eval()
    trie=EligibleTrie(inputs.tokens,device)
    novelty=inputs.novelty.to(device)
    from dataclasses import replace
    inputs.dm.cfg=replace(inputs.dm.cfg,eval_batch_size=4 if exact else 32,test_batch_size=4 if exact else 32,
                          num_workers=0,persistent_workers=False)
    for split,loader in [('validation',inputs.dm.val_dataloader()),('test',inputs.dm.test_dataloader())]:
        # Hash of the authenticated bundle binds the frozen origin as well as both ID maps.
        ref=inputs.manifest_sha256
        if not exact:
            evaluate_grid(inputs,model,loader,dataset=dataset,backbone=backbone,run='SFT_frozen',split=split,
                          checkpoint=ref,output_dir=out,omegas=(None,))
        variants=[('B0_exact_v005','v005',OMEGAS),('B0_exact_raw','raw',OMEGAS)] if exact else [
            ('B0b_v005','v005',OMEGAS),('B0b_sastilt','sastilt',OMEGAS),
            ('B0b_raw','raw',sorted(set(OMEGAS)|{1-a/8 for a in ALPHAS}))]
        pool_path=out/'SFT_frozen'/split/'beam100.parquet'
        pool_meta=pool_path.with_suffix('.json')
        with ExitStack() as stack:
            observers=[]
            for name,kind,grid in variants:
                for w in grid:
                    path=point_path(out,name,split,'beam',w)
                    identity=point_identity(inputs,dataset,backbone,name,split,'beam',w,ref,42,True)
                    if existing(path,identity) is None:
                        observe=stack.enter_context(record_point(inputs,path,identity,len(loader.dataset)))
                        observers.append((kind,w,observe))
            if not observers and (exact or pool_meta.exists()):
                continue
            append_pool=None
            if not exact:
                pool_path.parent.mkdir(exist_ok=True,parents=True)
                append_pool=stack.enter_context(_parquet(pool_path))
            started=time.monotonic()
            for batch in loader:
                batch=_move(batch,device)
                if exact:
                    scores=exhaustive(model,batch,trie)
                    ids=torch.arange(1,trie.n+1,device=device).expand_as(scores)
                    sas=None
                else:
                    ids,scores=decode(model,batch,trie,decoder='beam',k=100,normalized=True)
                    hist=unique_history(batch)
                    logits=teacher_scores(teacher,batch).double().masked_fill(~eligible_mask(hist,trie.n),-torch.inf)
                    sas=logits.gather(1,ids-1)-logits.logsumexp(1,keepdim=True)
                    users=[str(inputs.dm.id2user[i]) for i in batch['user_ids'].tolist()]
                    append_pool(dict(user_id=users,item_ids=ids.tolist(),log_probabilities=scores.tolist()))
                for kind,w,observe in observers:
                    observe(batch,tilted_top(ids,scores,novelty,w,kind,sas))
        if not exact:
            _write_json(pool_meta,dict(seconds=time.monotonic()-started,users=len(loader.dataset),
                                       input_sha256=ref,width=100))
    _write_json(out/('exact-complete.json' if exact else 'beam-complete.json'),
                dict(dataset=dataset,backbone=backbone,exact=exact,input_sha256=inputs.manifest_sha256))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--dataset',choices=('beauty','instruments'),required=True)
    p.add_argument('--backbone',choices=('tiger','gpt2'),required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--exact',action='store_true')
    a=p.parse_args()
    run(**vars(a))
