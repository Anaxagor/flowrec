import torch
from test_beauty_conditional_evaluation import tiny_tiger


def test_full_head_init_and_adaptation():
    from scripts.beauty_conditional.rt22_model import RT22ConditionalTiger

    inputs, ref, batch = tiny_tiger()
    model = RT22ConditionalTiger(ref.eval(), head_conditioning=True).eval()
    omega = torch.tensor([.1, .9])
    ids = inputs.tokens[batch['target_item_ids'] - 1][:, None].expand(-1, 10, -1)
    reference = ref.candidate_token_logits(batch, candidate_token_ids=ids)
    output = model.candidate_token_logits(dict(batch, omega=omega), candidate_token_ids=ids)
    assert torch.equal(reference, output)
    output.square().mean().backward()
    assert model.model.lm_head.linear.weight.grad.norm() > 0
    assert model.model.lm_head.up.weight.grad.norm() > 0
    assert model.conditioner[-1].weight.grad.norm() > 0
    assert all(p.requires_grad for p in model.parameters())
