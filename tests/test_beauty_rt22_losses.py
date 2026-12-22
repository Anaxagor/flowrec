from types import SimpleNamespace

import pytest
import torch

from scripts.beauty_conditional import rt22_losses as rt
from scripts.beauty_conditional.rt22_model import RT22Tiger
from scripts.beauty_conditional.train import unique_history
from test_beauty_conditional_training import setup_toy


@pytest.mark.parametrize("method",rt.METHODS)
def test_group_matches_exact_enumeration_with_collisions_and_invalid_gold(method,monkeypatch):
    base,inputs,trie,batch=setup_toy()
    inputs.tail=torch.tensor([False]+[True]*6+[False]*10)
    history=unique_history(batch)
    # First user's gold duplicates both fixed anchors; the second user's gold is in history.
    batch['target_item_ids']=torch.tensor([2,3])
    joint=torch.tensor([2,4]); sas=torch.tensor([2,4])
    monkeypatch.setattr(trie,"policy_sample",lambda base,e,h,n: torch.full((2,n),2))
    torch.manual_seed(453)
    items,n_policy,other,fallback=rt.proposal(base,{},inputs,trie,batch,history,method,
                                              None if method=='vg_self' else sas,joint)
    assert fallback==1 and items.shape==(2,8)
    self_mode=method=='vg_self'
    assert n_policy==(5 if self_mode else 4)
    for b in range(2):
        eligible=sorted(set(range(1,17))-set(history[b].tolist()))
        tail=[i for i in eligible if inputs.tail[i]]
        exploratory=tail if self_mode else eligible
        gold_slot=eligible if b==1 else [2]
        fixed=[[int(joint[b])]] if self_mode else [[int(joint[b])],[int(sas[b])]]
        assert items[b,:n_policy].tolist()==[2]*n_policy
        assert items[b,n_policy]==joint[b] and items[b,-2] in gold_slot and items[b,-1] in exploratory
        if not self_mode: assert items[b,5]==sas[b]
        pi=torch.tensor([i if i in eligible else 0 for i in range(17)],dtype=torch.double)
        pi/=pi.sum()
        expected=n_policy*pi/8
        for support in [*fixed,gold_slot,exploratory]:
            expected[support]+=1/(8*len(support))
        torch.testing.assert_close(expected.sum(),torch.tensor(1.,dtype=torch.double))
        assert torch.all(expected[eligible]>0)
        observed=rt.log_mixture(pi[items[b]].log(),n_policy,other[b]).exp()
        torch.testing.assert_close(observed,expected[items[b]],atol=1e-14,rtol=1e-12)


def test_detached_snis_and_corrected_grpo_gradients():
    p=torch.tensor([-.2,-.6,-.6,-2.],dtype=torch.double)
    lp=p.expand(2,-1).clone().requires_grad_()
    # Candidate 2 appears twice, each occurrence keeps its balance denominator.
    u=torch.tensor([[-2.,-.3,-.3,-.7],[.1,-.8,-.8,-.2]],dtype=torch.double,requires_grad=True)
    q=torch.tensor([[-1.,-.7,-.7,-1.2],[-1.2,-.5,-.5,-1.1]],dtype=torch.double,requires_grad=True)
    expected=(u.detach()-q.detach()).exp()
    expected/=expected.sum(1,keepdim=True)
    loss,weight,imp=rt.objective(lp,u,q,'snis_ce')
    torch.testing.assert_close(weight,expected)
    assert not weight.requires_grad and not imp.requires_grad
    g,gu,gq=torch.autograd.grad(loss,(lp,u,q),allow_unused=True)
    torch.testing.assert_close(g,-expected/2)
    assert gu is None and gq is None
    loss,_,_=rt.objective(lp,u,q,'grpo_mix')
    adv=(u.detach()-u.detach().mean(1,keepdim=True))/u.detach().std(1,unbiased=False,keepdim=True)
    torch.testing.assert_close(torch.autograd.grad(loss,lp)[0],-(p-q.detach()).exp()*adv/8)


@pytest.mark.parametrize("method",rt.METHODS)
def test_zero_gate_survives_training_and_active_gate_gets_gradient(method):
    base,inputs,trie,batch=setup_toy()
    ref=base.base.eval().requires_grad_(False)
    model=RT22Tiger(ref).eval()
    inputs=SimpleNamespace(novelty=inputs.novelty,tail=torch.tensor([False]+[True]*6+[False]*10))
    args=dict(teacher=None if method=='vg_self' else torch.tensor([2,4]),joint=torch.tensor([4,1]))
    opt=torch.optim.AdamW(model.conditioning_parameters(),lr=.01)
    loss,stats=rt.rt22_loss(model,ref,inputs,trie,batch,torch.tensor([.15,.85]),method,**args)
    assert 1<=stats['min_ess']<=stats['ess']<=8 and 0<stats['max_weight']<=1
    assert stats['max_old_policy_importance']<=8/(5 if method=='vg_self' else 4)+1e-8
    loss.backward()
    assert sum(p.grad.norm() for p in model.conditioning_parameters() if p.grad is not None)>0
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss,stats=rt.rt22_loss(model,ref,inputs,trie,batch,torch.ones(2),method,**args)
    assert stats['max_abs_residual']==0
    loss.backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in model.conditioning_parameters())
    assert all(p.grad is None for p in ref.parameters())
