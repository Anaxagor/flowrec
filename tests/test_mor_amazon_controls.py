import pytest
import torch

from scripts.mor_amazon.controls import tilted_top
from scripts.mor_amazon.gate import decision


def test_matched_gate_uses_full_curve_and_endpoint():
    baseline = [.62,.58,.54,.50,.45,.40]
    assert decision(baseline,baseline)['passed']
    assert not decision([.62,.58,.54,.50,.41,.40],baseline)['passed']
    assert not decision([.62,.58,.59,.50,.45,.40],baseline)['passed']
    assert not decision([.56,.54,.52,.50,.45,.40],baseline)['passed']
    assert not decision(baseline,[.4]*6)['passed']
    with pytest.raises(ValueError):
        decision([float('nan')]*6,baseline)


def test_tilts_use_true_support_and_stable_frozen_order():
    ids=torch.tensor([[3,2,1,4,5,6,7,8,9,10,11,12]])
    v=torch.tensor([0.,.05,0.,.05]+[.4]*9,dtype=torch.double)
    scores=torch.tensor([[0.,0.,0.]+[-2.]*9],dtype=torch.double)
    assert torch.equal(tilted_top(ids,scores,v,1.,'raw'),ids[:,:10])
    assert 2 not in tilted_top(ids,scores,v,0.,'raw')[0]
    assert tilted_top(ids,scores,v,0.,'v005')[0,-1]==3
    teacher=torch.zeros_like(scores)
    teacher[0,-1]=10
    assert tilted_top(ids,scores,v,1.,'sastilt',teacher)[0,0]==12
