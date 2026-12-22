import torch

from scripts.beauty_conditional.one_user import path_log_flows
from scripts.beauty_conditional.train import EligibleTrie
from flowrec.ft_methods.gflow.losses.detailed_balance import detailed_balance_loss
from flowrec.ft_methods.gflow.losses.q_distill import q_distill_loss
from flowrec.ft_methods.gflow.losses.subtrajectory_balance import subtrajectory_balance_loss


def test_known_flows_with_history_exclusion():
    tokens = torch.tensor([[2, 4], [1, 3], [2, 3], [1, 4]])
    trie = EligibleTrie(tokens, "cpu")
    reward = torch.tensor([2., 0., 1., 4.], dtype=torch.float64)
    flows = path_log_flows(trie, reward)
    expected = torch.tensor([[7, 3, 2], [7, 4, 0], [7, 3, 1], [7, 4, 4]], dtype=torch.float64)
    torch.testing.assert_close(flows.exp(), expected)
    flows = flows[reward > 0][None]
    rewards = flows[..., -1].exp()
    lp = flows.diff(dim=-1)
    db, _ = detailed_balance_loss(lp, flows[..., :-1], flows[..., 1:], rewards)
    subtb, _ = subtrajectory_balance_loss(lp, flows, rewards)
    mse, _ = q_distill_loss(flows[..., 1:], flows, torch.ones_like(lp, dtype=torch.bool))
    assert max(db.item(), subtb.item(), mse.item()) < 1e-14
