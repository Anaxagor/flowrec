import numpy as np
import pytest
import torch

from scripts.beauty_conditional.pareto_slate import SlateTeacher, mass
from scripts.beauty_conditional.slate_model import SlateTiger, draw_slate, losses
from scripts.beauty_conditional.slate_evaluate import front_stats
from scripts.beauty_conditional.train import unique_history
from test_beauty_conditional_training import setup_toy


def test_batch_teacher_matches_exact_conditionals_with_removals_ties_and_padding():
    rng = np.random.default_rng(42)
    teachers = [SlateTeacher(np.arange(1, n+1), *rng.integers(1, 10, (2, n))) for n in range(10, 60)]
    ids, s, v = (torch.nn.utils.rnn.pad_sequence([torch.tensor(getattr(t, key)) for t in teachers],
                                                 batch_first=True) for key in ("ids", "s", "v"))
    w = torch.linspace(0, 1, len(ids), dtype=torch.double)
    items, q = draw_slate(ids, s, v, w, torch.tensor(rng.random((len(ids), 10))), check=True)
    for row, teacher in enumerate(teachers):
        a, b, prefix = 0., 1., ()
        for rank, item in enumerate(items[row].tolist()):
            idx, left, right = teacher.choices(prefix, a, b)
            ref = np.zeros(ids.shape[1])
            ref[idx] = mass(left, right, w[row].item()) / mass(a, b, w[row].item())
            np.testing.assert_allclose(q[row, rank].numpy(), ref, atol=1e-12)
            j = int(np.flatnonzero(teacher.ids[idx] == item)[0])
            prefix += (idx[j],)
            a, b = left[j], right[j]


@pytest.mark.parametrize("context", ["rank_only", "conditional"])
def test_train_inference_parity_context_and_sft(context):
    base, _, trie, batch = setup_toy()
    model = SlateTiger(base.base, context).eval()
    batch["omega"] = torch.tensor([.1, .9])
    model.rank_offset.data.normal_()
    model.conditioner[-1].weight.data.normal_(0, .1)
    first = torch.tensor([2, 4])
    prompt = {k:v for k,v in batch.items() if not k.startswith("target")}
    items, trace = model.sample(trie, prompt, torch.Generator().manual_seed(7),
                                first_items=first, trace=True)
    assert torch.equal(items[:, 0], first)
    assert (items.sort(1).values.diff(dim=1) > 0).all()
    hist = unique_history(batch)
    assert not (items[:, :, None] == hist[:, None, :]).any()
    tokens = trie.tokens[items]
    logits = model.slate_logits(batch, tokens)
    torch.testing.assert_close(trace, logits.flatten(1, 2), rtol=2e-5, atol=2e-5)
    gold_logits = model.candidate_token_logits(batch, candidate_token_ids=tokens[:, :1])
    torch.testing.assert_close(gold_logits, logits[:, :1], rtol=2e-5, atol=2e-5)
    changed = tokens.clone()
    changed[:, 0] = trie.tokens[torch.tensor([7, 9])]
    later = model.slate_logits(batch, changed)[:, 1:]
    if context == "rank_only":
        torch.testing.assert_close(later, logits[:, 1:], rtol=0, atol=0)
    else:
        assert (later - logits[:, 1:]).abs().max() > 1e-4
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(np.setdiff1d(np.arange(1,17), h.numpy()))
                                            for h in hist], batch_first=True)
    s = (17 - ids).double().masked_fill(ids == 0, 0)
    sft, ce = losses(model, trie, batch, (ids, s, ids.double()), torch.rand(2, 10).double(), True)
    (sft + ce).backward()
    assert model.rank_offset.grad.norm() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_off_support_and_updated_front_match_brute_catalog():
    rng = np.random.default_rng(42)
    for _ in range(12):
        x, y = rng.integers(1, 15, (2, 45))
        dom = (x[:, None] >= x) & (y[:, None] >= y)
        dom = dom & ~dom.T
        keep = np.flatnonzero(dom.sum(0) < 10)
        teacher = SlateTeacher(keep+1, x[keep], y[keep])
        rows = [teacher.draw(.5, rng)[0], rng.choice(len(x), 10, replace=False)+1]
        a = [torch.tensor(z)[None].expand(2, -1) for z in (teacher.ids, teacher.s, teacher.v)]
        hits, shuffled, coherent = front_stats(torch.tensor(np.stack(rows)), *a)
        assert hits[0].all() and coherent[0].all()
        for r, items in enumerate(rows):
            live = np.ones(len(x), bool)
            for t, j in enumerate(items-1):
                assert hits[r, t].item() == (not dom[live, j].any())
                d = dom[:, j].sum()
                expect = 1/(1+d) if dom[items-1, j].sum() == d else 0
                assert shuffled[r, t].item() == pytest.approx(expect)
                live[j] = False
            assert not (coherent[r, 1:] & ~coherent[r, :-1]).any()
