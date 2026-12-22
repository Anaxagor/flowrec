from types import SimpleNamespace

import pytest
import torch

from scripts.beauty_conditional import rt21_losses as rt
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.train import unique_history
from test_beauty_conditional_training import setup_toy


def test_precomputed_joint_top_uses_product_and_stable_id_ties(tmp_path, monkeypatch):
    _, inp, _, batch = setup_toy()
    inp.dm = SimpleNamespace(train_dataset=range(2))
    inp.manifest_sha256 = "verified"
    logits = torch.tensor([[10.,4.,3.,1.5,-1.,-2.,-3.,-4.,-5.,-6.,-7.,-8.,-9.,-10.,-11.,-12.]]*2)
    # Item 2 wins SASRec in history 0 (item 1 is blocked), while items 3, 4
    # tie on S*V. Both have higher product than the most novel item 16.
    logits[:,3] = 3
    inp.novelty = torch.tensor([0.,.01,.01,.8,.8,.5,.5,.5,.5,.5,.5,.5,.5,.5,.5,.5,1.])
    monkeypatch.setattr(rt,"create_indexed_parts",lambda dm,unused:(dm.train_dataset,
        lambda ids:{k:v[ids] for k,v in batch.items()}))
    monkeypatch.setattr(rt,"teacher_scores",lambda teacher,b:logits[b["user_ids"]-1])
    teacher,joint,meta=rt.prepare_rt21_shortlist(inp,tmp_path,batch_size=1)
    assert teacher.tolist()==[2,1] and joint.tolist()==[3,4]
    assert meta["score_values_computed"]==32
    assert torch.equal(rt.load_rt21_shortlist(inp,tmp_path)[1],joint)
    inp.manifest_sha256="changed"
    with pytest.raises(ValueError,match="mismatch"):
        rt.load_rt21_shortlist(inp,tmp_path)


def test_branch_normalization_matches_enumeration_singletons_and_omega_one():
    base, inp, trie, batch = setup_toy()
    ref=base.base.eval()
    model=RTConditionalTiger(ref).eval()
    items=torch.tensor([[4,5,16],[2,4,9]])
    # Only item 4 remains under the first user's prefix [1].
    hist=torch.tensor([[1,2,3],[3,5,8]])
    enc=ref.cache_history_encoding(batch)
    logits=ref.candidate_token_logits(enc,candidate_token_ids=trie.tokens[items]).detach()
    observed=rt.valid_logp(ref,enc,trie,hist,items).detach()
    for b in range(2):
        eligible=(torch.arange(1,17)[:,None]!=hist[b]).all(1)
        for k,it in enumerate(items[b]):
            prefix=eligible.clone()
            expected=0.
            for d,token in enumerate(trie.tokens[it]):
                allowed=inp.tokens[prefix,d].unique()
                if b==0 and k==0 and d==1:
                    assert allowed.tolist()==[int(token)]
                expected+=logits[b,k,d,allowed].log_softmax(-1)[allowed==token].item()
                prefix &= inp.tokens[:,d]==token
            assert observed[b,k].item()==pytest.approx(expected,abs=1e-6)
    batch["history_item_ids"]=hist
    batch["history_mask"]=hist>0
    batch["target_item_ids"]=torch.tensor([4,2])
    loss,stats=rt.rt21_loss(model,ref,SimpleNamespace(novelty=inp.novelty),trie,batch,torch.ones(2),
                            "rt_vargrad",items[:,0],items[:,2])
    assert stats['max_abs_residual']<1e-6 and loss.abs()<1e-12


@pytest.mark.parametrize('method',['rt_vargrad','rt_grpo'])
def test_novelty_only_reward_accepts_no_teacher(method,monkeypatch):
    base,inp,trie,batch=setup_toy()
    ref=base.base.eval()
    model=RTConditionalTiger(ref).eval()
    items=torch.tensor([[2,2,3,7,9,13,16,2],[1,1,2,4,6,9,13,16]])
    omega=torch.tensor([.15,.85])
    monkeypatch.setattr(rt,'rt21_proposal',lambda *args,**kwargs:items)
    loss,stats=rt.rt21_loss(model,ref,SimpleNamespace(novelty=inp.novelty),trie,batch,omega,method)
    expected=rt.valid_logp(ref,ref.cache_history_encoding(batch),trie,unique_history(batch),items).detach()
    expected_u=expected+8*(1-omega[:,None])*inp.novelty[items].double().log()
    assert stats['mean_log_u']==pytest.approx(expected_u.mean().item(),abs=1e-6)
    assert loss.item()==pytest.approx(rt.rt_objective(expected,expected_u,method).item(),abs=1e-6)
    loss.backward()
    assert sum(p.grad.norm().item() for p in model.conditioning_parameters())>0


def test_mixed_proposal_preserves_joint_sas_gold_duplicates(monkeypatch):
    model,_,trie,batch=setup_toy()
    hist=unique_history(batch)
    monkeypatch.setattr(trie,'policy_sample',lambda base,e,h,n:torch.full((2,n),2))
    monkeypatch.setattr(trie,'uniform_sample',lambda h,n:torch.full((2,n),7))
    sas=torch.tensor([3,4])
    joint=torch.tensor([2,4])
    group=rt.rt21_proposal(model,{},trie,batch,hist,'rt_vargrad',sas,joint)
    assert group.tolist()==[[2,2,2,2,2,3,2,7],[2,2,2,2,4,4,4,7]]
    with pytest.raises(ValueError,match="Ineligible"):
        rt.rt21_proposal(model,{},trie,batch,hist,'rt_vargrad',sas,torch.tensor([1,4]))
