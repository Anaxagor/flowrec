import pytest
import torch

from scripts.beauty_conditional.evaluate import SIDTrie, decode, _logits
from scripts.beauty_conditional.omega_heads import MultiHeadTiger, InterpolatedHead
from test_beauty_conditional_evaluation import tiny_tiger


def test_disjoint_gradients_and_interpolation():
    head = InterpolatedHead(torch.nn.Linear(3, 5), 5)
    x = torch.randn(4, 2, 3)
    with torch.no_grad():
        for i, m in enumerate(head.heads):
            m.weight.mul_(1 + i)
    with head.condition(torch.tensor([0., .75])):
        y = head(x)
        torch.testing.assert_close(y, torch.cat([head.heads[0](x[:2]), head.heads[3](x[2:])]))
        y.square().sum().backward()
    assert [m.weight.grad is not None for m in head.heads] == [True, False, False, True, False]
    with head.condition([.3125, 1.]):
        y = head(x)
        torch.testing.assert_close(y[:2], .75*head.heads[1](x[:2])+.25*head.heads[2](x[:2]))
        torch.testing.assert_close(y[2:], head.heads[4](x[2:]))
    with pytest.raises(RuntimeError):
        head(x)
    for invalid in [-.1, 1.01, float('nan'), []]:
        with pytest.raises(ValueError), head.condition(invalid):
            head(x)


def test_tiger_init_and_packed_beam():
    inputs, base, batch = tiny_tiger()
    model = MultiHeadTiger(base).eval()
    trie = SIDTrie(inputs.tokens, "cpu")
    batch = dict(batch, omega=torch.tensor([.125, 1.]))
    ids = inputs.tokens[:6].reshape(2, 3, -1)
    ref = base.candidate_token_logits(batch, candidate_token_ids=ids)
    torch.testing.assert_close(model.candidate_token_logits(batch, candidate_token_ids=ids), ref)
    assert torch.equal(model.decode(batch,trie,decoder='beam')[0], decode(base,batch,trie,decoder='beam')[0])
    with torch.no_grad():
        model.model.lm_head.heads[1].weight.mul_(1.5)
        model.model.lm_head.heads[4].weight.mul_(2)
    result = model.candidate_token_logits(batch, candidate_token_ids=ids)
    torch.testing.assert_close(result[0], ref[0]*1.25)
    torch.testing.assert_close(result[1], ref[1]*2.)
    encoded = model._history_encoder_outputs(batch)
    prefix = torch.full((2,10,1), model.decoder_start_token_id)
    with model.decoder_condition(.125):
        torch.testing.assert_close(_logits(model, encoded, prefix), _logits(base, encoded, prefix)*1.25)


def test_mixed_omega_beam_scores_and_reloading():
    inputs, base, batch = tiny_tiger()
    model = MultiHeadTiger(base).eval()
    torch.manual_seed(89)
    with torch.no_grad():
        for head in model.model.lm_head.heads:
            head.weight.add_(torch.randn_like(head.weight)*0.07)
    reloaded = MultiHeadTiger(base).eval()
    reloaded.load_state_dict(model.state_dict())
    batch = dict(batch, omega=torch.tensor([.15, .95]))
    trie = SIDTrie(inputs.tokens, "cpu")
    ids, score = reloaded.decode(batch, trie, decoder="beam", k=10)
    sids = inputs.tokens[ids-1]
    direct = model.candidate_token_logits(batch, candidate_token_ids=sids)
    from scripts.beauty_conditional.train import EligibleTrie, unique_history
    expected = EligibleTrie(inputs.tokens, "cpu").transitions(
        direct, ids, unique_history(batch)
    )[0].sum(-1)
    torch.testing.assert_close(score, expected)
    for i, w in enumerate(batch["omega"]):
        with model.decoder_condition(float(w)):
            ref, ss = decode(model, batch, trie, decoder="beam", k=10)
        assert torch.equal(ids[i], ref[i])
        torch.testing.assert_close(score[i], ss[i])
