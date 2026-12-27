import torch

from scripts.beauty_conditional.section5 import preference, exploration, gradients
from scripts.beauty_conditional.classic_full import paired_backward


def test_preference_cdfs():
    u = (torch.arange(10000,dtype=torch.double)+.5)/10000
    for name,mean,var in [("uniform",.5,1/12),("dir_05_05",.5,1/8),
                          ("dir_2_2",.5,.05),("dir_5_1",5/6,5/252),("endpoints",.5,.15)]:
        w=preference(u,name)
        assert abs(float(w.mean())-mean)<2e-6 and abs(float(w.var(unbiased=False))-var)<2e-6
        assert w.min()>=0 and w.max()<=1 and w.diff().min()>=0
    assert (w==0).sum()==2000 and (w==1).sum()==2000


def test_exploration_valid_only():
    logits=torch.tensor([[[100.,0.,99.],[1.,1.,1.]]])
    valid=torch.tensor([[[True,True,False],[False,False,True]]])
    torch.testing.assert_close(exploration(logits,valid,.1),torch.tensor([[[.95,.05,0.],[0.,0.,1.]]]))


def test_detach_and_measurements():
    model=torch.nn.Module()
    model.base=torch.nn.Linear(2,2,bias=False)
    model.conditioner=torch.nn.Linear(2,2,bias=False)
    h=model.base(torch.eye(2))+model.conditioner(torch.eye(2))
    sft,aux=h.sum(),-h.sum()
    stats=gradients(model,sft,aux,.25,True)
    assert all(p.grad is None for p in model.parameters())
    assert stats["conditioner"]["cosine"]==-1
    paired_backward(model,sft,.25*aux,True)
    for n,mod in [("tiger",model.base),("conditioner",model.conditioner)]:
        assert stats[n]["combined"]==mod.weight.grad.norm().item()
