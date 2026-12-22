import numpy as np
import pytest
import torch

from scripts.beauty_conditional.pareto_slate import SlateTeacher, mass, sample_slate, slate_losses
from scripts.beauty_conditional.rt_model import RTConditionalTiger
from scripts.beauty_conditional.train import unique_history
from test_beauty_conditional_training import setup_toy


def test_slate_intervals_match_independent_ray_sort_and_ties():
    rng = np.random.default_rng(42)
    for _ in range(10):
        s, v = rng.integers(1, 9, (2, 18))
        teacher = SlateTeacher(np.arange(1, 19), s, v)
        leaves = list(teacher.leaves())
        cuts = np.unique(np.r_[0., 1., (np.arctan2(v[:, None], s)*2/np.pi).ravel()])
        for l, h in zip(cuts[:-1], cuts[1:]):
            u = (l+h)/2
            theta = u*np.pi/2
            key = np.minimum(s/np.cos(theta), v/np.sin(theta))
            expected = np.lexsort((np.arange(len(s)), -v, -s, -key))[:10]+1
            where = [path for path, a, b in leaves if a<=u<b]
            assert len(where)==1
            np.testing.assert_array_equal(teacher.ids[list(where[0])], expected)
        for w in (0., .3, .5, 1.):
            np.testing.assert_allclose(sum(mass(a,b,w) for _,a,b in leaves), 1.)
            items,q = teacher.draw(w,rng)
            _,lo,hi = next(x for x in leaves if np.array_equal(teacher.ids[list(x[0])],items))
            np.testing.assert_allclose(q.sum(1),1.)
            idx=np.array([np.flatnonzero(teacher.ids==i)[0] for i in items])
            np.testing.assert_allclose(q[np.arange(10),idx].prod(),mass(lo,hi,w),atol=1e-14)
            for t in range(1,10):
                assert not q[t,idx[:t]].any()


def test_tied_coordinates_are_resolved_before_weakly_dominated_items():
    teacher = SlateTeacher([5, 3, 7, 9], [.8, .8, .8, .4], [.8, .8, .4, .8])
    paths = [(tuple(teacher.ids[list(p)]), a, b) for p, a, b in teacher.leaves(4)]
    assert paths == [((3, 5, 7, 9), 0., .5), ((3, 5, 9, 7), .5, 1.)]


def test_same_remaining_items_different_order_changes_next_distribution():
    # Coordinates are deliberately asymmetric away from the first two winners.
    teacher=SlateTeacher(np.arange(1,5),[.9,.65,.6,.35],[.6,.9,.4,.7])
    options={}
    for path,a,b in teacher.leaves(3):
        prefix=tuple(teacher.ids[list(path[:2])])
        options.setdefault(prefix,set()).add(teacher.ids[path[2]])
    assert options[1,2]!=options[2,1]


@torch.no_grad()
def test_expected_prefix_ce_matches_teacher_slate_cross_entropy():
    base, _, trie, batch = setup_toy()
    model = RTConditionalTiger(base.base, injection="output_concat").eval()
    batch = {key: value[:1] for key, value in batch.items()}
    batch["omega"] = torch.tensor([.5])
    teacher = SlateTeacher([2, 4, 6, 12], [.9, .65, .6, .35], [.6, .9, .4, .7])
    expected_ce = expected_nll = 0.
    for path, lo, hi in teacher.leaves(3):
        # Replay each positive-mass trajectory once, then integrate over trajectories.
        picks = []
        a, b = 0., 1.
        for t, i in enumerate(path):
            ids, low, high = teacher.choices(path[:t], a, b)
            j = int(np.flatnonzero(ids == i)[0])
            picks.append(j)
            a, b = low[j], high[j]

        class Replay:
            def choice(self, n, p):
                return picks.pop(0)

        _, ce = slate_losses(model, trie, batch, [teacher], Replay(), k=3)
        expected_ce += (hi - lo) * ce.item()
        items = torch.tensor(teacher.ids[list(path)])[None, :]
        for t in range(3):
            # Recompute only the observed prefix, never feeding future items.
            tokens = trie.tokens[items[:, :t+1]].flatten(1)[:, None]
            logits = model.candidate_token_logits(batch, candidate_token_ids=tokens)
            excluded = torch.cat((unique_history(batch), items[:, :t]), 1)
            lp, _, _ = trie.transitions(logits[:, :, -2:], items[:, t:t+1], excluded)
            expected_nll -= (hi - lo) * lp.mean().item() / 3
    assert expected_ce == pytest.approx(expected_nll, abs=1e-6)


def test_cpu_forward_gradient_and_unique_draws():
    base, _, trie, batch = setup_toy()
    model=RTConditionalTiger(base.base,injection='output_concat',encoding='raw').eval()
    batch["omega"]=torch.tensor([.1,.9])
    teachers=[]
    for hist in unique_history(batch):
        ids=np.setdiff1d(np.arange(1,17),hist.numpy())
        teachers.append(SlateTeacher(ids,ids,17-ids))
    sft,ce=slate_losses(model,trie,batch,teachers,np.random.default_rng(3))
    assert torch.isfinite(sft+ce) and sft>0 and ce>0
    (sft+ce).backward()
    for block in (model.model.encoder,model.model.decoder,model.conditioner):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters())
    gen=torch.Generator().manual_seed(7)
    a=sample_slate(model,trie,batch,generator=gen)
    b=sample_slate(model,trie,batch,generator=gen.manual_seed(7))
    assert a.shape==(2,10) and torch.equal(a,b)
    assert (a.sort(1).values.diff(dim=1)>0).all()
    assert not (a[:,:,None]==unique_history(batch)[:,None,:]).any()
    with pytest.raises(ValueError):
        sample_slate(model,trie,batch,14)


def test_sampling_after_forced_start_uses_no_purchase_and_excludes_duplicates():
    base, _, trie, batch = setup_toy()
    model = RTConditionalTiger(base.base, injection="output_concat").eval()
    prompt = {k: v for k, v in batch.items() if not k.startswith("target_")}
    prompt["omega"] = torch.tensor([.1, .9])
    first = torch.tensor([5, 6])
    items = sample_slate(model, trie, prompt, first_items=first)
    assert torch.equal(items[:, 0], first)
    assert (items.sort(1).values.diff(dim=1) > 0).all()
    assert not (items[:, :, None] == unique_history(prompt)[:, None, :]).any()
    with pytest.raises(ValueError):
        sample_slate(model, trie, prompt, first_items=torch.tensor([1, 6]))
    with pytest.raises(ValueError):
        sample_slate(model, trie, prompt, k=0)
    invalid = SlateTeacher(np.arange(1, 17), np.arange(1, 17), np.arange(1, 17))
    with pytest.raises(ValueError, match="teacher candidates"):
        slate_losses(model, trie, prompt, [invalid, invalid], np.random.default_rng(42))
