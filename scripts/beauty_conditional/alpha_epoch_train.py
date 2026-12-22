"""Full-data Beauty alpha experiment. Select best on validation and test that checkpoint."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from flowrec.ft_methods.calibration import calibrate_from_loss_pairs
from scripts.beauty_conditional.alpha_tb import build_sampler
from scripts.beauty_conditional.alpha_v2_cache import V2AlphaCache
from scripts.beauty_conditional.alpha_v2_model import AlphaV2Tiger, EVAL_ALPHAS, evaluate_alpha_v2_grid
from scripts.beauty_conditional.alpha_v2_tb import alpha_tb_step
from scripts.beauty_conditional.inputs import load_inputs, read_json
from scripts.beauty_conditional.train import _move, selection

def write(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temp.replace(path)

def checkpoint(path,data):
    tmp=path.with_suffix(".tmp")
    torch.save(data,tmp)
    tmp.replace(path)

def train(arm,mode,b,source,cache_root,output):
    seed=42
    cfg=read_json(source)
    inputs=load_inputs(dict(cfg,input_batching={"eval_batch_size":512,"test_batch_size":512}))
    folder=cache_root/arm
    cache=V2AlphaCache(folder,input_manifest_sha256=inputs.manifest_sha256,base_family={"A":"sasrec","B":"historical"}[arm])
    meta=sha256_file(folder/"manifest.json")
    assert meta==read_json(cache_root/f"preflight_{arm}.json")["cache_manifest_sha256"]
    for k,v in cache.manifest["output_sha256"].items():
        if sha256_file(folder/k)!=v: raise ValueError(f"{arm}/{k} checksum mismatch")
    inputs.teacher.cuda()
    switch=math.ceil(640*32/b)
    sampler=build_sampler(inputs,curriculum_steps=switch)
    ds,collate=create_indexed_parts(inputs.dm,None)
    assert len(ds)==131413
    fixed={"conditional":None,"fixed0":0,"fixed8":8}[mode]
    tag=f"{arm}_{mode}"
    dest=output/tag
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"complete.json").exists(): return
    def fresh():
        torch.manual_seed(seed)
        return AlphaV2Tiger(inputs.model,inputs.tokens).cuda().train()
    cal_path=output/f"calibration-{arm}-b{b}.json"
    if not cal_path.exists():
        model=fresh()
        rng=torch.Generator(device="cuda").manual_seed(seed)
        ids=torch.randperm(len(ds),generator=torch.Generator().manual_seed(seed)).split(b)[:5]
        def pairs():
            for rows in ids:
                out=alpha_tb_step(model,_move(collate(rows.tolist()),"cuda"),cache,sampler,step=0,tb_weight=None,generator=rng)
                yield out.sft_loss,out.tb_loss
        cal=calibrate_from_loss_pairs(pairs(),list(model.parameters()),target_ratio=1.)
        write(cal_path,dict(weight=cal["weight"],details=cal,batch=b,cache=meta))
        del model
    cal=read_json(cal_path)
    assert cal["cache"]==meta and cal["batch"]==b
    model=fresh()
    opt=torch.optim.AdamW(model.optimizer_groups(),weight_decay=.01)
    rng=torch.Generator(device="cuda").manual_seed(seed)
    config=dict(arm=arm,mode=mode,batch=b,train_examples=len(ds),seed=seed,lr=[3e-5,3e-4],
                tb_weight=cal["weight"],sampler_switch_step=switch,min_epochs=10,patience=5,max_epochs=500,
                selection="validation Beam-10 HV, strict improvement",cache_manifest_sha256=meta,
                init_sha256=cfg["input_sha256"]["tiger_checkpoint"],test_from="best.pt")
    if (dest/"config.json").exists(): assert read_json(dest/"config.json")==config
    else: write(dest/"config.json",config)
    start_epoch,offset,step,stale,best=1,0,0,0,-1.
    last=dest/"last.pt"
    def state(epoch,pos):
        return dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,offset=pos,step=step,
                    best=best,stale=stale,config=config,rng=rng.get_state(),cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state())
    if last.exists():
        data=torch.load(last,map_location="cpu",weights_only=True)
        assert data["config"]==config
        model.load_state_dict(data["model"]); opt.load_state_dict(data["optimizer"])
        start_epoch,offset,step,best,stale=(data[k] for k in ("epoch","offset","step","best","stale"))
        rng.set_state(data["rng"]); torch.set_rng_state(data["cpu_rng"]); torch.cuda.set_rng_state(data["cuda_rng"])
        del data
    alphas=(0,1,2,4,8) if fixed is None else (fixed,)
    for epoch in range(start_epoch,501):
        if epoch>10 and stale>=5: break
        ids=torch.randperm(len(ds),generator=torch.Generator().manual_seed(seed+epoch-1))
        for pos in range(offset,len(ds),b):
            idx=ids[pos:pos+b]
            opt.zero_grad(set_to_none=True)
            out=alpha_tb_step(model,_move(collate(idx.tolist()),"cuda"),cache,sampler,step=step,
                              tb_weight=cal["weight"],generator=rng,alpha=fixed)
            out.loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step(); step+=1
            if step==1 or step%20==0 or pos+b>=len(ds):
                with (dest/"steps.jsonl").open("a") as log:
                    log.write(json.dumps(dict(epoch=epoch,seen=min(pos+b,len(ds)),step=step,loss=out.loss.item(),grad=grad.item()))+"\n")
            if step%50==0 or pos+b>=len(ds): checkpoint(last,state(epoch,min(pos+b,len(ds))))
        offset=0
        with TemporaryDirectory(dir=dest) as tmp:
            rows=evaluate_alpha_v2_grid(inputs,model,inputs.dm.val_dataloader(),run=tag,split="validation",
                    checkpoint=last,output_dir=tmp,alphas=alphas,decoders=("beam",))
            if len(rows)!=len(alphas) or any(row["users"]!=22363 for row in rows): raise ValueError("Incomplete validation")
            hv,_=selection(rows)
        if not math.isfinite(hv): raise ValueError("Nonfinite validation HV")
        if hv>best:
            best,stale=hv,0
            checkpoint(dest/"best.pt",dict(model=model.state_dict(),epoch=epoch,step=step,hv=hv,config=config))
        else: stale+=1
        write(dest/f"validation-epoch-{epoch}.json",dict(epoch=epoch,hv=hv,best=best,stale=stale,
              points=[{k:r[k] for k in ("alpha","ndcg","novelty","ild","tail_ndcg","users")} for r in rows]))
        checkpoint(last,state(epoch+1,0))
    path=dest/"best.pt"
    selected=torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(selected["model"])
    eval_grid=EVAL_ALPHAS if fixed is None else (fixed,)
    for split,loader in (("validation",inputs.dm.val_dataloader()),("test",inputs.dm.test_dataloader())):
        rows=evaluate_alpha_v2_grid(inputs,model,loader,run=tag,split=split,checkpoint=path,output_dir=dest/"evaluation",alphas=eval_grid)
        assert len(rows)==2*len(eval_grid) and all(r["users"]==22363 for r in rows)
    write(dest/"complete.json",dict(best_epoch=selected["epoch"],best_sha256=sha256_file(path),steps=step,validation_hv=best))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=["A","B"],required=True)
    p.add_argument("--mode",choices=["conditional","fixed0","fixed8"],required=True)
    p.add_argument("--batch",dest="b",required=True,type=int)
    p.add_argument("--source",type=Path,default=Path("inputs.json"))
    p.add_argument("--cache-root",type=Path,default=Path("cache"))
    p.add_argument("--output",type=Path,default=Path("runs/epochs"))
    train(**vars(p.parse_args()))
