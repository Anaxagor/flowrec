import json
from pathlib import Path

import pytest
import torch

from flowrec.ft_methods.mogfn import cache
from flowrec.ft_methods.mogfn.conditioning import INJECTIONS, RTConditionalTiger
from flowrec.ft_methods.mogfn.calibration import calibrate
from flowrec.ft_methods.mogfn.scalarization import dense_target
from flowrec.ft_methods.mogfn.flows import EligibleTrie
from flowrec.ft_methods.mogfn.checkpoints import capture_progress, resume_progress
from scripts.beauty_conditional import classic_full as fit
from test_beauty_conditional_evaluation import tiny_tiger


def test_constrained_stop_does_not_require_beating_sft_hv():
    h = [dict(epoch=i, accuracy_ratio=.96, beam_hv=.01, beam_tail_ndcg=.1) for i in range(1,16)]
    h[12]["beam_tail_ndcg"] = .2
    assert not fit.stopping(h, .02, floor=.95)
    assert fit.select_epoch(h, floor=.95)["epoch"] == 13
    h[12]["accuracy_ratio"] = .94
    assert fit.stopping(h, .02, floor=.95)
    h[13]["beam_hv"] = .011
    assert not fit.stopping(h, .02, floor=.95)
    assert not fit.stopping(h, .02, floor=None)  # fixed w < 1 still uses HV


@pytest.mark.parametrize("injection", INJECTIONS)
def test_block_attention_per_path(injection):
    inputs, base, batch = tiny_tiger()
    model = RTConditionalTiger(base, injection=injection).eval()
    with torch.no_grad():
        model.conditioner[-1].weight.normal_(std=.01)
    batch["omega"] = torch.tensor([.15, .81])
    ids = inputs.tokens[torch.tensor([[7,43,9,38],[23,53,4,10]])]
    def run(pack):
        model.base.pack_sid_candidates = pack
        model.zero_grad(set_to_none=True)
        logits = model.candidate_token_logits(batch, candidate_token_ids=ids)
        logits.square().mean().backward()
        return logits.detach(), {k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
    a, ga = run(False)
    b, gb = run(True)
    torch.testing.assert_close(a,b,rtol=2e-5,atol=5e-6)
    assert ga.keys()==gb.keys()
    for name in ga:
        torch.testing.assert_close(ga[name],gb[name],atol=1e-5,rtol=2e-4)
    ids[:,1] = inputs.tokens[84]
    other = model.candidate_token_logits(batch, candidate_token_ids=ids)
    torch.testing.assert_close(other[:,[0,2,3]],b[:,[0,2,3]],rtol=0,atol=0)


def test_cache_order_mask_and_content(tmp_path):
    z=torch.tensor([[-41.,2.,3.,1.],[32.,-200.,0.,.1]])
    v=torch.tensor([.2,.7,.85,0.])
    spec=dict(rows=2,items=4,teacher="sha")
    folder=tmp_path/"cache"
    idx=torch.tensor([1,0,1])
    history=torch.tensor([[3,0],[1,2],[4,2]])
    cache.build(folder,spec,v,[(torch.arange(2),z)],logits=True)
    matrix=cache.RewardCache(folder,spec)
    for w in [0.,.25,.5,.75,1.]:
        omega=torch.full((3,),w)
        got, scores=matrix.lookup(idx,history,omega,8)
        torch.testing.assert_close(scores,z[idx])
        ref=dense_target(z[idx],v,history,omega,"F1",tau=8.)
        torch.testing.assert_close(got,ref,rtol=1e-5,atol=1e-12)
    with pytest.raises(ValueError,match="provenance"):
        cache.RewardCache(folder,dict(spec,teacher="other"))
    with pytest.raises(ValueError,match="order"):
        cache.build(tmp_path/"bad",spec,v,[(torch.tensor([1,0]),z)])
    (folder/"log_s.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="Corrupt"):
        cache.RewardCache(folder,spec)


def test_resume_mid_epoch_restores_both_generators_and_optimizer(tmp_path):
    batches = torch.arange(20).split(5)
    def simulate(resume):
        torch.manual_seed(101)
        rng = torch.Generator().manual_seed(7)
        model = torch.nn.Linear(5,1)
        opt = torch.optim.AdamW(model.parameters(),lr=.004)
        log=tmp_path/"log"
        log.write_text("")
        for pos,x in enumerate(batches,1):
            opt.zero_grad()
            y=model(x+torch.rand(5)+torch.rand(5,generator=rng))
            y.square().sum().backward()
            opt.step()
            with log.open("a") as f:
                print(json.dumps(dict(epoch=1,step=pos,batch=pos)),file=f)
            if pos==2 and resume:
                f=tmp_path/"state.pt"
                torch.save(capture_progress(model,opt,rng,"cpu",{},1,2,1.,2,10),f)
                log.write_text(log.read_text()+"partial")
                model=torch.nn.Linear(5,1)
                opt=torch.optim.AdamW(model.parameters(),lr=.03)
                rng=torch.Generator().manual_seed(111)
                off,seen=resume_progress(f,log,model,opt,rng,"cpu",{},1,0,1.,batches)
                assert off==2 and seen==10
        assert len(log.read_text().splitlines())==4
        return model.state_dict(),opt.state_dict()
    torch.testing.assert_close(simulate(True),simulate(False),rtol=0,atol=0)


@pytest.mark.parametrize("value",[0.,float("nan"),float("inf")])
def test_bad_norm(value):
    with pytest.raises(FloatingPointError):
        calibrate([dict(sft=.3,aux=value)],1.)


def test_leaf_lookup_matches_explicit_flow():
    trie=EligibleTrie(torch.tensor([[2,4],[1,3],[2,3],[1,4]]),"cpu")
    q=torch.tensor([[.1,.2,0.,.7]],dtype=torch.float64)
    logits=torch.randn(1,3,2,6)
    _,lp,_=trie.transitions(logits,torch.tensor([[1,2,4]]),torch.tensor([[3]]),q)
    torch.testing.assert_close(lp.sum(-1).exp(),q[:,[0,1,3]])
    scores=trie.transitions(logits,torch.tensor([[0,3,5]]),torch.tensor([[3]]),strict=False)[0]
    assert scores.isneginf().all()


def test_yaml_protocol_and_strict_settings(tmp_path):
    from flowrec.ft_methods.mogfn.config import training_args
    source = Path("configs/mogfn/protocol.yaml")
    args = fit.parse_args(training_args(source) + ["--root=inputs", "--device=cpu", "--output=out"])
    fit.check_options(args)
    assert (args.loss, args.injection, args.path_sampler) == ("tb", "decoder_film", "policy")
    assert (args.num_beams, args.num_return_sequences, args.test_beams) == (100, 20, 100)
    assert (args.auxiliary_draws, args.exploration_epsilon, args.accuracy_floor) == (4, .1, .95)
    assert not args.detach_conditioner
    for old, new in (("eligible_children", "full_vocabulary"), ("strict_constraints: true", "strict_constraints: false"),
                     ("sft_weight: 1.0", "sft_weight: 0.0"), ("tau: 8", "tau: 4")):
        path = tmp_path / "wrong.yaml"
        path.write_text(source.read_text().replace(old,new))
        with pytest.raises(ValueError):
            training_args(path)


def test_tiger_rejects_bad_explicit_and_resolved_widths():
    _, m, batch = tiny_tiger()
    with pytest.raises(ValueError,match="cover"):
        m.generate(batch,num_beams=10,num_return_sequences=20)
    with pytest.raises(ValueError,match="cover"):
        m.generate(batch,num_return_sequences=m._num_beams+1)
    with pytest.raises(ValueError,match="cover"):
        m.generate(batch,num_beams=1)
    with pytest.raises(ValueError,match="eligible"):
        dense_target(torch.zeros(1,2),torch.ones(2),torch.tensor([[2,1]]),torch.tensor([.5]),"F1")


def test_sparse_metrics_and_exact_sampling():
    from flowrec.evaluation.mogfn_metrics import distribution
    from scripts.mogfn.diagnose import sample, sampling_stats
    from flowrec.evaluation.sid_exact import Exhaustive
    inputs, m, batch = tiny_tiger()
    trie = EligibleTrie(inputs.tokens,"cpu")
    exact = Exhaustive(trie,inputs.tokens,m.decoder_start_token_id)
    with torch.inference_mode():
        lp = exact(m,batch)[:,1:].double()
        p = lp.exp()
        torch.testing.assert_close(p.sum(1),torch.ones(2,dtype=p.dtype),atol=2e-6,rtol=0)
        q = torch.zeros_like(p)
        q[:,69]=1.
        stats=distribution(q,p)
        assert torch.isinf(stats["kl_pi_q"]).all()
        assert stats["reverse_infinite"].all() and stats["js"].isfinite().all()
        torch.testing.assert_close(stats["outside_support"],p.sum(1)-p[:,69])
        draws = sample(m,[batch],trie,torch.Generator().manual_seed(7),1024,.5)
        out=sampling_stats(draws,p,q)
        torch.testing.assert_close(out["sample_mode_freq"].flatten(),out["policy_mode_prob"],rtol=0,atol=.05)
        assert (p.gather(1,draws)>0).all()


def test_report_groups_the_fixed_grid_and_rejects_partial_or_duplicate_points():
    import pandas as pd
    from scripts.mogfn.report import summarize, GRID
    rows = pd.DataFrame([dict(weight=w,run=str(w),checkpoint_sha256=str(w),variant="fixed",seed=42,
                              method="db", reward="F1",tau=8,sampler="curriculum",num_beams=20,
                              accuracy_floor=.95,epochs=15,ndcg10=w,novelty10=1.-w,coverage10=w)
                         for w in GRID])
    result = summarize(rows).iloc[0]
    assert result.training_epochs==75 and result.runs==5
    assert result.hv==pytest.approx(.375)
    for partial in (rows.iloc[:-1],pd.concat([rows,rows.iloc[:1]])):
        with pytest.raises(ValueError,match="Incomplete"):
            summarize(partial)
