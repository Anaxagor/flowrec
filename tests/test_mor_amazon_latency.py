import json

import numpy as np
import pytest
import torch

from scripts.beauty_conditional.train import EligibleTrie, eligible_mask, unique_history
from scripts.mor_amazon import latency
from scripts.mor_amazon.models import make_student
from scripts.mor_amazon.report import latency_rows
from test_beauty_conditional_evaluation import tiny_tiger


@torch.inference_mode()
def test_serving_routes_match_independent_tiger_and_teacher_scores(monkeypatch):
    x, ref, raw = tiny_tiger()
    batch = {k:v[:1] for k,v in raw.items() if k != "target_item_ids"}
    trie = EligibleTrie(x.tokens,"cpu")
    levels = (0., .4, 1.)
    rng = {w:torch.Generator().manual_seed(7) for w in levels}
    ids, lp = latency.decode(ref,batch,trie,decoder="beam",k=100,normalized=True)
    full = latency.exhaustive(ref,batch,trie)
    valid = eligible_mask(unique_history(batch),trie.n)
    teacher_logits = torch.linspace(-3,4,trie.n)[None,:]
    calls = []
    def teacher_score(_teacher, _batch):
        calls.append("teacher")
        return teacher_logits
    monkeypatch.setattr(latency,"teacher_scores",teacher_score)
    decode = latency.decode
    def counted_decode(*a,**kw):
        calls.append("decode")
        return decode(*a,**kw)
    monkeypatch.setattr(latency,"decode",counted_decode)
    for name in ("B0b_sastilt","B0b_v005","B0b_raw","B0_exact_v005","B0_exact_raw"):
        calls.clear()
        actual = latency.serve({None:ref},object(),x.novelty,trie,batch,name,"beam",levels,rng)
        exact = name.startswith("B0_exact")
        cand = torch.arange(1,trie.n+1)[None,:] if exact else ids
        score = full if exact else lp
        for items,w in zip(actual,levels):
            v = x.novelty[cand].double()
            if not name.endswith("_raw"):
                v = v.clamp_min(.05)
            expected = score.double()+8*(1-w)*v.log()
            if name.endswith("_sastilt"):
                l = teacher_logits.double().masked_fill(~valid,-torch.inf).log_softmax(1)
                expected += .5*w*l.gather(1,cand-1)
            assert torch.equal(items,cand.gather(1,expected.argsort(1,descending=True)[:,:10]))
        assert calls.count("decode") == (0 if exact else 1)
        assert calls.count("teacher") == int(name.endswith("_sastilt"))
    student = make_student(ref)
    for decoder in ("beam","sample"):
        result = latency.serve({None:student},None,x.novelty,trie,batch,"M1_vargrad_self",decoder,levels,rng)
        for w, ids in zip(levels,result):
            with latency.condition(student,torch.tensor([w])):
                expected, _ = decode(student,batch,trie,decoder=decoder,k=10,
                                     generator=torch.Generator().manual_seed(7),normalized=True)
            assert torch.equal(ids,expected)


def test_paired_grid_clock_receipt_and_report(tmp_path):
    device=torch.device("cpu")
    info=[dict(row=i,user_id=f"fixture-{i}",history_len=1) for i in range(6)]
    batches=[(q,dict(user_ids=torch.tensor([q["row"]]),history_item_ids=torch.tensor([[117]]),
                     history_mask=torch.tensor([[True]]))) for q in info]
    levels=list(latency.OMEGAS)
    calls=[]
    def serve(_batch, group, rngs):
        calls.append(len(group))
        return [torch.randperm(100,generator=rngs[w])[:10][None,:]+1 for w in group]
    grids={"matched_6":levels}
    samples = latency.measure(serve,batches,grids,levels,device,2)
    assert len(samples)==12 and calls.count(6)==13 and calls.count(1)==73
    # The temporary receipt tests the reporting contract. CPU fixture durations never enter benchmark outputs.
    cell=tmp_path/"beauty"/"tiger"
    p=tmp_path/"inputs/beauty/manifest.json"
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    sha=latency.sha256_file(p)
    gpu=dict(name="synthetic",uuid="synthetic-gpu-uuid")
    path=latency.timing_path(cell,"B0b_v005",None,"test","beam")
    path.parent.mkdir(parents=True)
    (cell.parent/"latency_device.json").write_text(json.dumps(gpu))
    record=dict(identity=dict(schema=1,dataset="beauty",backbone="tiger",method="B0b_v005",seed=None,
                              split="test",decoder="beam",queries=info,gpu=gpu,rounds=2,batch_size=1,
                              warmup="fixture",checkpoints={latency.wkey(w):sha for w in levels},
                              input_manifest_sha256=sha),samples=samples)
    path.write_text(json.dumps(record))
    vals=latency.report_latency(cell,"B0b_v005",None,"test","beam",0.,sha,sha)
    assert vals["single_query_seconds"]==np.median([s["single_seconds"]["0"] for s in samples])
    assert vals["serving_grid_seconds_matched_6"]==np.median([s["grid_seconds"]["matched_6"] for s in samples])
    rows=latency_rows(tmp_path)
    assert len(rows)==7 and [r["timing"] for r in rows].count("grid")==1
    with pytest.raises(ValueError,match="provenance disagree"):
        latency.report_latency(cell,"B0b_v005",None,"test","beam",0.,"wrong",sha)
    (cell.parent/"latency_device.json").write_text(json.dumps(dict(uuid="other GPU")))
    with pytest.raises(ValueError,match="different physical GPUs"):
        latency.report_latency(cell,"B0b_v005",None,"test","beam",0.,sha,sha)


def test_latency_loads_selected_weights_and_precomputed_soups(tmp_path):
    inputs, inputs_model, _ = tiny_tiger()
    inputs.model, inputs.manifest_sha256 = inputs_model, "fixture-bundle"
    cell = tmp_path / "beauty/tiger"
    hashes = []
    param = next(iter(dict(inputs_model.named_parameters())))
    for method, shift in (("F_w0",.1),("F_w1",.3)):
        run = cell / "runs" / method / "seed-42"
        run.mkdir(parents=True)
        config = dict(dataset="beauty", backbone="tiger", method=method, seed=42, input_manifest_sha256="fixture-bundle")
        (run/"config.json").write_text(json.dumps(config))
        model = make_student(inputs_model,conditioned=False)
        with torch.no_grad():
            dict(model.named_parameters())[param].add_(shift)
        torch.save(dict(model=model.state_dict(),config=config,epoch=9),run/"best.pt")
        h = latency.sha256_file(run/"best.pt")
        hashes.append(h)
        for file in ("complete.json","selection.json"):
            (run/file).write_text(json.dumps(dict(best_epoch=9,checkpoint_sha256=h)))
        chosen, checkpoint = latency.serving_models(inputs,cell,method,42,"cpu",[latency.FIXED[method]])
        torch.testing.assert_close(dict(chosen[None].named_parameters())[param],dict(model.named_parameters())[param])
        assert set(checkpoint.values())=={h}
    soup_dir = cell/"runs/soup/seed-42"
    soup_dir.mkdir(parents=True)
    (soup_dir/"complete.json").write_text(json.dumps(dict(endpoint_sha256=hashes,input_manifest_sha256="fixture-bundle")))
    models, _ = latency.serving_models(inputs,cell,"soup",42,"cpu",[0.,.5,1.])
    torch.testing.assert_close(dict(models[.5].named_parameters())[param],dict(inputs_model.named_parameters())[param]+.2)
    (cell/"runs/F_w0/seed-42/selection.json").write_text(json.dumps(dict(checkpoint_sha256="wrong")))
    with pytest.raises(ValueError,match="Selection receipt differs"):
        latency.serving_models(inputs,cell,"soup",42,"cpu",[0.,.5,1.])
