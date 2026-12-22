from types import SimpleNamespace

import pytest
import torch

from flowrec.models.sasrec import SASRec
from flowrec.models.tiger import TigerModel
from scripts.beauty_conditional.evaluate import decode
from scripts.beauty_conditional.inputs import prepare_archived_tiger
from scripts.beauty_conditional.train import (ConditionalTiger, EligibleTrie, METHODS, dense_target,
    losses, log_components, teacher_scores, unique_history, weighted_sft)


def setup_toy():
    torch.manual_seed(1952)
    torch.set_num_threads(1)
    tokens = torch.tensor([[a, b] for a in range(1, 5) for b in range(5, 9)])
    base = TigerModel(4, 2, 1, use_user_token=False, semantic_id_mapping={
        str(i): t for i,t in enumerate(tokens.tolist())}, embedding_dim=16,
        num_heads=2, d_kv=8, dim_feedforward=24, num_encoder_layers=1,
        num_decoder_layers=1, dropout=0.)
    prepare_archived_tiger(base)
    teacher = SASRec(dict(item_vocab_size=17, max_history_len=3, d_model=8, nhead=2,
                          num_layers=1, dropout=0., pos_drop=0.)).eval()
    ids = torch.tensor([[0,1,1], [3,5,8]])
    targets = torch.tensor([2,4])
    batch = dict(user_ids=torch.tensor([1,2]), history_item_ids=ids, history_mask=ids.ne(0),
                 history_token_ids=tokens[(ids-1).clamp_min(0)], target_item_ids=targets,
                 history_token_mask=ids.ne(0).unsqueeze(-1).expand(-1,-1,2).contiguous(),
                 target_token_ids=tokens[targets-1], target_token_mask=torch.ones(2,2,dtype=torch.bool))
    inputs = SimpleNamespace(tokens=tokens, teacher=teacher, novelty=torch.linspace(0,1,17))
    return ConditionalTiger(base).eval(), inputs, EligibleTrie(tokens,"cpu"), batch


def test_bypass_logits_top10_and_conditioning():
    model, _, trie, batch = setup_toy()
    tokens = batch["target_token_ids"][:, None]
    assert torch.equal(model.base(batch).logits, model(batch).logits)
    assert torch.equal(model.base(batch).logits, model.candidate_token_logits(batch, candidate_token_ids=tokens)[:,0])
    assert torch.equal(decode(model.base, batch, trie, decoder="beam")[0], decode(model,batch,trie,decoder="beam")[0])
    model.bypass = False
    def logits(w):
        return model.candidate_token_logits(dict(batch,omega=torch.full((2,),w)),candidate_token_ids=tokens)[:,0]
    assert (logits(0.) - logits(1.)).abs().max() > 0
    torch.testing.assert_close(model(dict(batch,omega=torch.zeros(2))).logits, logits(0.))
    w = torch.tensor([0., .7])
    l = logits(.5)
    result = weighted_sft(l,tokens[:,0],batch["target_token_mask"],w)
    direct = -l.log_softmax(-1)[1,torch.arange(2),tokens[1,0]].mean()*.7/2
    torch.testing.assert_close(result,direct)


def test_reward_endpoints_and_prefix_subtree_enumeration():
    _, inp, trie, batch = setup_toy()
    h = unique_history(batch)
    scores = teacher_scores(inp.teacher,batch)
    items = torch.tensor([[2,3], [1,2]])
    expected = inp.teacher(batch).scores.gather(1,items)
    torch.testing.assert_close(teacher_scores(inp.teacher,batch,items),expected)
    for w in [0.,1.]:
        omega = torch.full((2,),w)
        torch.testing.assert_close(dense_target(scores,inp.novelty[1:],h,omega,"F2"),
                                   dense_target(scores,inp.novelty[1:],h,omega,"F3"), atol=1e-14,rtol=1e-12)
    q = dense_target(scores,inp.novelty[1:],h,torch.tensor([.4,.7]),"F3")
    logits = torch.randn(2,2,2,50)
    lp, ideal, ce = trie.transitions(logits, items, h, q)
    for b in range(2):
        for k,it in enumerate(items[b]):
            sid = inp.tokens[it-1]
            for d in range(2):
                prefix = inp.tokens[:,:d].eq(sid[:d]).all(1)
                children = inp.tokens[prefix & q[b].gt(0),d].unique()
                mass = torch.stack([q[b,prefix & inp.tokens[:,d].eq(v)].sum() for v in children])
                target = mass / mass.sum()
                chosen = children.eq(sid[d])
                direct = logits[b,k,d,children].log_softmax(0)
                # q is normalized, hence the product from the root recovers absolute prefix flow.
                prefix_flow = q[b, prefix & inp.tokens[:,d].eq(sid[d])].sum()
                torch.testing.assert_close(ideal[b,k,:d+1].sum().exp(), prefix_flow)
                torch.testing.assert_close(ideal[b,k,d], target[chosen].log().squeeze())
                torch.testing.assert_close(lp[b,k,d], direct[chosen].squeeze())
                torch.testing.assert_close(ce[b,k,d], -(target*direct).sum())


@pytest.mark.parametrize("method", METHODS)
def test_each_loss_step(method):
    model, inp, trie, batch = setup_toy()
    model.bypass = False
    omega = torch.tensor([.25,.75])
    allowed = torch.ones(2,17,dtype=torch.bool)
    allowed.scatter_(1,batch["history_item_ids"],False)
    r,v = log_components(teacher_scores(inp.teacher,batch), inp.novelty[None,1:])
    normalizers = torch.stack([x.masked_fill(~allowed[:,1:],-torch.inf).logsumexp(1) for x in (r,v)],1)
    sft,aux = losses(model,inp,trie,batch,method=method,formulation="F3",omega=omega,group_size=4,
                     normalizers=normalizers)
    gradient = torch.autograd.grad(aux,model.prefix.parameters(),retain_graph=True)
    assert all(g.isfinite().all() and g.norm() > 0 for g in gradient)
    (sft+aux).backward()
    torch.optim.AdamW(model.parameters(),lr=1e-4).step()
