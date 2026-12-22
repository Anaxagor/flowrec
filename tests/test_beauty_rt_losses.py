import copy

import pytest
import torch

from scripts.beauty_conditional.rt_losses import (
    reference_logp, rt_loss, rt_objective, rt_proposal, top_novelty,
)
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.train import unique_history
from test_beauty_conditional_training import setup_toy


def test_mixed_group_preserves_duplicate_anchor_and_observed_item_exclusion(monkeypatch):
    model, _, trie, batch = setup_toy()
    history = unique_history(batch)
    order = torch.arange(1, 17)
    assert torch.equal(top_novelty(order, history), torch.tensor([2, 1]))
    monkeypatch.setattr(trie, "policy_sample", lambda base, encoded, hist, n: torch.full((2,n),2))
    monkeypatch.setattr(trie, "uniform_sample", lambda hist, n: torch.full((2,n),2))
    group = rt_proposal(model, {}, trie, batch, history, "rt_vargrad", torch.tensor([2,4]), order)
    assert group.tolist() == [[2]*8, [2,2,2,2,1,4,4,2]]
    assert not group.requires_grad
    with pytest.raises(ValueError,match="Ineligible"):
        rt_proposal(model, {}, trie, batch, history, "rt_vargrad", torch.tensor([1,4]), order)
    assert rt_proposal(model, {}, trie, batch, history, "rt_grpo").shape == (2,8)


def test_reference_teacher_forcing_matches_exhaustive_full_vocab_path_scores():
    model, _, trie, batch = setup_toy()
    items = torch.tensor([[2,3,7],[1,2,4]])
    paths = trie.tokens[items]
    target = reference_logp(model.base, batch, paths)
    expected = torch.zeros_like(target)
    # Independent decoder forwards for each token on each candidate.
    for j in range(items.size(1)):
        for t in range(paths.size(2)):
            b = dict(batch, target_token_ids=paths[:,j,:t+1],
                     target_token_mask=torch.ones_like(paths[:,j,:t+1], dtype=torch.bool))
            logits = model.base(b).logits[:,-1]
            expected[:,j] += logits.log_softmax(-1).gather(1,paths[:,j,t:t+1]).squeeze(1).detach()
    torch.testing.assert_close(target,expected)
    assert not target.requires_grad
    constrained = trie.transitions(model.base.candidate_token_logits(batch, candidate_token_ids=paths),
                                   items, unique_history(batch))[0].sum(-1)
    assert not torch.allclose(target,constrained)


def test_objective_gradients_and_historywise_normalization():
    lp = torch.tensor([[2.,3.,1.],[0.,-2.,1.]], requires_grad=True)
    u = torch.tensor([[4.,4.,5.],[-4.,-3.,-4.]], requires_grad=True)
    b, m = lp.shape
    d = lp.detach()-u.detach()
    vg = rt_objective(lp,u,"rt_vargrad")
    grads = torch.autograd.grad(vg,(lp,u),allow_unused=True)
    torch.testing.assert_close(grads[0], 2*(d-d.mean(1,keepdim=True))/(b*(m-1)))
    assert grads[1] is None
    grpo = rt_objective(lp,u,"rt_grpo")
    grads = torch.autograd.grad(grpo,(lp,u),allow_unused=True)
    adv = (u.detach()-u.mean(1,keepdim=True).detach())/u.detach().std(1,unbiased=False,keepdim=True)
    torch.testing.assert_close(grads[0], -adv/(b*m))
    assert grads[1] is None
    near_optimum = u.detach() + torch.tensor([[3.],[-1.]])
    assert rt_objective(near_optimum,u,"rt_vargrad").item() == 0


@pytest.mark.parametrize("method",["rt_grpo","rt_vargrad"])
def test_rt_step_scores_eight_items_and_leaves_reference_and_teacher_untouched(method,monkeypatch):
    model, inputs, trie, batch = setup_toy()
    ref = copy.deepcopy(model.base).eval()
    model = RTConditionalTiger(ref).eval()
    w = torch.tensor([.1,.9])
    kwargs = dict(teacher_top=torch.tensor([3,4]), novelty_order=torch.arange(16,0,-1))
    original = inputs.teacher._encode_history
    calls = []
    def record(*args):
        calls.append(True)
        return original(*args)
    monkeypatch.setattr(inputs.teacher,"_encode_history",record)
    loss, stats = rt_loss(model,ref,inputs,trie,batch,w,method,**kwargs)
    assert stats['sampled_items_scored'] == 16 and len(calls) == 1
    assert torch.isfinite(loss)
    loss.backward()
    assert sum(p.grad.norm().item() for p in model.conditioning_parameters()) > 0
    assert all(p.grad is None for p in ref.parameters())
    assert all(p.grad is None for p in inputs.teacher.parameters())


def test_train_shortlist_is_eligible_and_rejected_after_hash_or_manifest_mismatch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts.beauty_conditional import rt_losses
    _, inputs, _, batch = setup_toy()
    inputs.dm = SimpleNamespace(train_dataset=range(3))
    inputs.manifest_sha256 = "0123456789abcdef"*4
    def collate(rows):
        return {key: value[torch.tensor(rows)] for key,value in batch.items()}
    monkeypatch.setattr(rt_losses,"create_indexed_parts",lambda dm,unused:(dm.train_dataset,collate))
    tops, order, meta = rt_losses.prepare_shortlist(inputs,[1,0,1],tmp_path,device="cpu")
    scores = inputs.teacher(batch).scores.detach()
    for i in range(2):
        blocked = set(batch["history_item_ids"][i].tolist())
        expected = max((v for v in range(1,17) if v not in blocked),key=lambda v:scores[i,v])
        assert tops[i].item() == expected
    assert meta["score_values_computed"] == 2*16
    torch.testing.assert_close(rt_losses.load_shortlist(inputs,tmp_path,required_indices=[1])[1],order)
    with pytest.raises(ValueError,match="cover"):
        rt_losses.load_shortlist(inputs,tmp_path)
    inputs.manifest_sha256 = "another-manifest"
    with pytest.raises(ValueError,match="mismatch"):
        rt_losses.load_shortlist(inputs,tmp_path,required_indices=[1])
    inputs.manifest_sha256 = meta["input_manifest_sha256"]
    with (tmp_path/"shortlist.pt").open("ab") as file:
        file.write(b"altered")
    with pytest.raises(ValueError,match="mismatch"):
        rt_losses.load_shortlist(inputs,tmp_path,required_indices=[1])
