import torch
import torch.nn.functional as F

from test_beauty_conditional_evaluation import tiny_tiger


def test_balanced_loss_centers_each_group_and_preserves_input():
    from scripts.beauty_conditional.rt_balanced import centered_huber

    residual = torch.tensor([[2., 2., 2.], [0., 0., 9.]], requires_grad=True)
    expected = F.smooth_l1_loss(residual - residual.mean(1, keepdim=True),
                                torch.zeros_like(residual), beta=2)
    torch.testing.assert_close(centered_huber(residual), expected)
    torch.testing.assert_close(centered_huber(residual + torch.tensor([[19.], [-3.]])), expected)
    centered_huber(residual).backward()
    torch.testing.assert_close(residual.grad.sum(1), torch.zeros(2))


def test_adaln_and_head_match_sft_then_receive_gradients():
    from scripts.beauty_conditional.rt_balanced import AdaptiveTiger

    inputs, ref, batch = tiny_tiger()
    ref.eval().requires_grad_(False)
    model = AdaptiveTiger(ref).eval()
    omega = torch.tensor([0., .7])
    ids = inputs.tokens[batch['target_item_ids'] - 1]
    batch = dict(batch, omega=omega)
    candidates = ids[:, None, :].expand(-1, 3, -1)
    original = ref.candidate_token_logits(batch, candidate_token_ids=candidates)
    logits = model.candidate_token_logits(batch, candidate_token_ids=candidates)
    assert torch.equal(logits, original)
    assert all(p.requires_grad for p in model.base.parameters())
    F.cross_entropy(logits[:, 0].transpose(1, 2), ids).backward()
    assert model.model.lm_head.base.weight.grad.norm() > 0
    assert model.model.lm_head.up.weight.grad.norm() > 0
    assert model.conditioner[-1].weight.grad.norm() > 0
    assert all(p.grad is None for p in ref.parameters())
